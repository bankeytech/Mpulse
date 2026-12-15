# tests/test_pipeline.py
"""Unit tests for the MPulse pipeline and its core safety guarantees.

Covers nine properties that must never regress:
  1. The arbiter never downgrades a rule-engine hit.
  2. The arbiter escalates low-confidence classifier output.
  3. The summarizer scrubs forbidden reassurance phrases.
  4. The pipeline short-circuits emergencies and multi-turn triages PII-free.
  5. The rule engine routes unqualified "bleeding" to PRIORITY.
  6. The summarizer nulls out hallucinated numbers with no textual anchor.
  7. The summarizer preserves numbers the mother's words actually support.
  8. The kill switch short-circuits the pipeline with no side effects.
  9. Resuming the kill switch restores normal triage.

Test-isolation invariant: every test that constructs an MPulsePipeline or a
KillSwitch MUST inject an isolated flag_file (via tmp_path). Otherwise a
failing test leaves logs/kill_switch.flag on disk and the next
`python -m src.bot` run boots up paused — a real production footgun.
The `_no_leaked_kill_switch_flag` autouse fixture below enforces this.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.alerts import AlertDispatcher
from src.arbiter import SafetyArbiter
from src.bot import MPulsePipeline
from src.kill_switch import KillSwitch
from src.logger import AuditLogger
from src.schemas import CaseSummary, ClassifierResult, RuleResult, TriageLevel


@pytest.fixture(autouse=True)
def _no_leaked_kill_switch_flag():
    """Guard against tests writing to the real logs/kill_switch.flag.

    A previous test that forgot to inject an isolated KillSwitch would have
    written the real flag file, and the next `python -m src.bot` invocation
    would boot paused. Fail loudly instead of shipping a silent prod footgun.
    """
    real_flag = Path("logs") / "kill_switch.flag"
    assert not real_flag.exists(), (
        f"Test pollution detected: {real_flag} exists before this test. "
        f"Either a previous test wrote to the real flag file (missing "
        f"flag_file=tmp_path/...) or a manual bot run left it behind. "
        f"Delete it with `rm logs/kill_switch.flag` and fix the offending "
        f"test."
    )
    yield


class _StubSummarizer:
    """Deterministic stand-in for CaseSummarizer that never calls an LLM.

    Mirrors the real summarizer's fallback behavior — an incomplete summary
    with a clarifying question — so tests are fast, offline, and reproducible
    regardless of whether Ollama happens to be running on the host.
    """

    def summarize(self, messages: list[dict[str, str]]) -> CaseSummary:
        last = messages[-1]["content"] if messages else ""
        return CaseSummary(
            chief_complaint=last.strip() or "unspecified symptom",
            is_complete=False,
            clarifying_question=(
                "How long have you had this symptom and how severe is it?"
            ),
        )


def _isolated_kill_switch(tmp_path) -> KillSwitch:
    """Return a KillSwitch whose flag file lives inside tmp_path.

    Never touches logs/kill_switch.flag — see the module docstring.
    """
    return KillSwitch(flag_file=tmp_path / "kill_switch.flag")


# ---------------------------------------------------------------------- #
# 1. Arbiter never downgrades a rule hit
# ---------------------------------------------------------------------- #

def test_arbiter_never_downgrades_rule_hit() -> None:
    rule_result = RuleResult(
        triggered=True,
        level=TriageLevel.EMERGENCY,
        matched_rules=["heavy_bleeding"],
    )
    classifier_result = ClassifierResult(
        level=TriageLevel.ROUTINE, confidence=0.99
    )

    decision = SafetyArbiter().decide(rule_result, classifier_result)

    assert decision.final_level == TriageLevel.EMERGENCY


# ---------------------------------------------------------------------- #
# 2. Arbiter escalates low-confidence classifier output
# ---------------------------------------------------------------------- #

def test_arbiter_escalates_on_low_confidence() -> None:
    rule_result = RuleResult(triggered=False)
    classifier_result = ClassifierResult(
        level=TriageLevel.ROUTINE, confidence=0.50
    )

    decision = SafetyArbiter().decide(rule_result, classifier_result)

    assert decision.final_level == TriageLevel.PRIORITY
    assert decision.escalated_due_to_uncertainty is True


# ---------------------------------------------------------------------- #
# 3. Summarizer scrubs forbidden reassurance phrases
# ---------------------------------------------------------------------- #

def test_summarizer_scrubs_forbidden_phrases() -> None:
    from src.summarizer import CaseSummarizer  # local import keeps stub isolated

    raw = json.dumps(
        {
            "chief_complaint": "headache",
            "is_complete": False,
            "clarifying_question": "You are fine, how long has it lasted?",
        }
    )

    summary = CaseSummarizer().parse_and_validate(raw, "headache")

    assert summary.clarifying_question is not None
    assert "you are fine" not in summary.clarifying_question.lower()


# ---------------------------------------------------------------------- #
# 4. Pipeline emergency short-circuit + multi-turn PII-free audit
# ---------------------------------------------------------------------- #

def test_pipeline_emergency_short_circuit_and_multiturn(tmp_path) -> None:
    alerts_file = tmp_path / "alerts.jsonl"
    audit_file = tmp_path / "audit.jsonl"

    pipeline = MPulsePipeline(
        summarizer=_StubSummarizer(),
        logger=AuditLogger(audit_file),
        alerts=AlertDispatcher(alerts_file),
        # Inject an isolated kill switch so we never touch the real flag file.
        kill_switch=_isolated_kill_switch(tmp_path),
    )

    # --- Case A: Turn 1 emergency short-circuits the summarizer. ---
    reply_a = pipeline.handle_message("mother_a", "I am having heavy bleeding")
    assert "nearest hospital or clinic immediately" in reply_a.lower(), (
        f"expected emergency template, got: {reply_a!r}"
    )

    alert_lines = alerts_file.read_text(encoding="utf-8").splitlines()
    assert len(alert_lines) == 1, (
        f"expected exactly 1 alert for the emergency case, "
        f"got {len(alert_lines)}"
    )
    alert_record = json.loads(alert_lines[0])
    assert alert_record["level"] == "EMERGENCY"
    assert alert_record["telegram_sent"] is False  # no bot token in tests


def test_pipeline_multiturn_clarify_then_triage(tmp_path) -> None:
    alerts_file = tmp_path / "alerts.jsonl"
    audit_file = tmp_path / "audit.jsonl"

    pipeline = MPulsePipeline(
        summarizer=_StubSummarizer(),
        logger=AuditLogger(audit_file),
        alerts=AlertDispatcher(alerts_file),
        kill_switch=_isolated_kill_switch(tmp_path),
    )

    # --- Case B Turn 1: mild symptom -> clarifying question, no triage yet. ---
    reply_b1 = pipeline.handle_message("mother_b", "I have a mild backache")
    assert reply_b1.endswith("?"), (
        f"expected a clarifying question on turn 1, got: {reply_b1!r}"
    )
    assert not alerts_file.exists() or alerts_file.read_text().strip() == ""
    assert not audit_file.exists() or audit_file.read_text().strip() == ""

    # --- Case B Turn 2: user provides detail -> approved template. ---
    reply_b2 = pipeline.handle_message(
        "mother_b", "Just 2 hours, mild, 20 weeks"
    )
    assert reply_b2, "expected a non-empty approved template"
    assert not reply_b2.endswith("?"), (
        f"expected a final template, not another question; got: {reply_b2!r}"
    )

    # Audit log must not contain the raw user id.
    audit_content = audit_file.read_text(encoding="utf-8")
    assert audit_content.strip(), "expected audit entries after final triage"
    assert "mother_b" not in audit_content, (
        "raw user id leaked into the audit log — AuditLogger must hash it"
    )

    # The final triage also dispatches an alert.
    alert_lines = alerts_file.read_text(encoding="utf-8").splitlines()
    assert len(alert_lines) == 1
    assert "mother_b" not in alert_lines[0]


# ---------------------------------------------------------------------- #
# 5. Rule engine routes unqualified "bleeding" to PRIORITY (not EMERGENCY)
# ---------------------------------------------------------------------- #

def test_rule_engine_bleeding_triggers_priority() -> None:
    from src.rules import RuleEngine

    rule_result = RuleEngine().evaluate("i am bleeding")

    assert rule_result.triggered is True, (
        "unqualified 'bleeding' must trigger a rule — it is never routine"
    )
    assert rule_result.level == TriageLevel.PRIORITY, (
        f"bare 'bleeding' should route to PRIORITY, got {rule_result.level!r}"
    )
    assert "vaginal_bleeding" in rule_result.matched_rules, (
        f"expected 'vaginal_bleeding' in matched rules, "
        f"got {rule_result.matched_rules!r}"
    )


# ---------------------------------------------------------------------- #
# 6. Summarizer strips hallucinated numbers with no textual anchor
# ---------------------------------------------------------------------- #

def test_summarizer_strips_hallucinated_numbers() -> None:
    from src.summarizer import CaseSummarizer

    raw = json.dumps(
        {
            "chief_complaint": "bleeding",
            "duration_hours": 12.0,
            "gestational_weeks": 28,
            "severity_reported": "moderate",
            "danger_signs": [],
            "is_complete": True,
        }
    )

    summary = CaseSummarizer().parse_and_validate(
        raw,
        fallback_text="i am bleeding\nmoderate",
        source_text="i am bleeding\nmoderate",
    )

    # "i am bleeding\nmoderate" contains no digits, no duration time words,
    # and no gestational words. Both numeric fields were invented.
    assert summary.duration_hours is None, (
        f"hallucinated duration_hours should be nulled, "
        f"got {summary.duration_hours!r}"
    )
    assert summary.gestational_weeks is None, (
        f"hallucinated gestational_weeks should be nulled, "
        f"got {summary.gestational_weeks!r}"
    )

    # Non-numeric fields are not touched by grounding.
    assert summary.severity_reported == "moderate"
    assert summary.chief_complaint == "bleeding"


# ---------------------------------------------------------------------- #
# 7. Summarizer preserves numbers the mother's words actually support
# ---------------------------------------------------------------------- #

def test_summarizer_preserves_grounded_numbers() -> None:
    from src.summarizer import CaseSummarizer

    raw = json.dumps(
        {
            "chief_complaint": "backache",
            "duration_hours": 5.0,
            "gestational_weeks": 28,
            "severity_reported": "mild",
            "danger_signs": [],
            "is_complete": True,
        }
    )

    summary = CaseSummarizer().parse_and_validate(
        raw,
        fallback_text="started 5 hours ago, 28 weeks pregnant",
        source_text="started 5 hours ago, 28 weeks pregnant",
    )

    assert summary.duration_hours == 5.0, (
        f"grounded duration_hours should survive, got {summary.duration_hours!r}"
    )
    assert summary.gestational_weeks == 28, (
        f"grounded gestational_weeks should survive, "
        f"got {summary.gestational_weeks!r}"
    )


# ---------------------------------------------------------------------- #
# 8. Kill switch pauses the pipeline: no LLM, no audit, no alert
# ---------------------------------------------------------------------- #

def test_pipeline_paused_short_circuits_without_side_effects(
    tmp_path, monkeypatch
) -> None:
    """When the kill switch is engaged, even an emergency message must not
    reach the rule engine, summarizer, classifier, audit log, or alert
    dispatcher. The mother instead receives PAUSED_SAFETY_MESSAGE."""
    from src.kill_switch import PAUSED_SAFETY_MESSAGE

    # Control the ambient env: MPULSE_PAUSED must not be forcing pause,
    # and the CHEW chat we're going to pause must be recognizable as
    # authorized (some KillSwitch implementations check this at pause()).
    monkeypatch.delenv("MPULSE_PAUSED", raising=False)
    monkeypatch.setenv("ALERT_CHAT_ID", "chew_chat_1")

    alerts_file = tmp_path / "alerts.jsonl"
    audit_file = tmp_path / "audit.jsonl"

    kill_switch = _isolated_kill_switch(tmp_path)
    kill_switch.pause("chew_chat_1")
    assert kill_switch.is_paused() is True, (
        "pause() should leave the kill switch paused"
    )

    pipeline = MPulsePipeline(
        summarizer=_StubSummarizer(),
        logger=AuditLogger(audit_file),
        alerts=AlertDispatcher(alerts_file),
        kill_switch=kill_switch,
    )

    # A red-flag emergency message — normally this would short-circuit the
    # LLM and write both an audit record and an alert. While paused it must
    # return the safety notice verbatim and touch nothing.
    reply = pipeline.handle_message("mother_x", "I have heavy bleeding")

    assert reply == PAUSED_SAFETY_MESSAGE, (
        f"paused pipeline must return PAUSED_SAFETY_MESSAGE verbatim, "
        f"got: {reply!r}"
    )
    assert not audit_file.exists() or audit_file.read_text().strip() == "", (
        "audit.jsonl must remain empty while paused"
    )
    assert not alerts_file.exists() or alerts_file.read_text().strip() == "", (
        "alerts.jsonl must remain empty while paused"
    )


# ---------------------------------------------------------------------- #
# 9. Resume restores normal triage
# ---------------------------------------------------------------------- #

def test_pipeline_resumes_after_kill_switch_resume(
    tmp_path, monkeypatch
) -> None:
    """After kill_switch.resume() succeeds (no MPULSE_PAUSED env override),
    the pipeline must handle emergencies again and write audit/alert records."""
    from src.kill_switch import PAUSED_SAFETY_MESSAGE

    monkeypatch.delenv("MPULSE_PAUSED", raising=False)
    monkeypatch.setenv("ALERT_CHAT_ID", "chew_chat_1")

    alerts_file = tmp_path / "alerts.jsonl"
    audit_file = tmp_path / "audit.jsonl"

    kill_switch = _isolated_kill_switch(tmp_path)
    kill_switch.pause("chew_chat_1")

    pipeline = MPulsePipeline(
        summarizer=_StubSummarizer(),
        logger=AuditLogger(audit_file),
        alerts=AlertDispatcher(alerts_file),
        kill_switch=kill_switch,
    )

    # --- While paused: emergency message is short-circuited. ---
    assert (
        pipeline.handle_message("mother_x", "I have heavy bleeding")
        == PAUSED_SAFETY_MESSAGE
    )
    assert not alerts_file.exists() or alerts_file.read_text().strip() == ""

    # --- Resume: MPULSE_PAUSED is unset, so this must succeed. ---
    resumed = kill_switch.resume("chew_chat_1")
    assert resumed is True, (
        "resume() should return True when MPULSE_PAUSED is not set"
    )
    assert kill_switch.is_paused() is False

    # --- After resume: normal emergency short-circuit runs again. ---
    reply = pipeline.handle_message(
        "mother_y", "I am bleeding heavily and I feel dizzy"
    )
    assert "nearest hospital or clinic immediately" in reply.lower(), (
        f"expected emergency template after resume, got: {reply!r}"
    )

    # The resumed triage must produce exactly one EMERGENCY alert and
    # at least one audit line, mirroring test #4.
    alert_lines = alerts_file.read_text(encoding="utf-8").splitlines()
    assert len(alert_lines) == 1, (
        f"expected exactly 1 alert after resume, got {len(alert_lines)}"
    )
    assert json.loads(alert_lines[0])["level"] == "EMERGENCY"

    audit_content = audit_file.read_text(encoding="utf-8")
    assert audit_content.strip(), "expected audit entries after resumed triage"
    assert "mother_y" not in audit_content, (
        "raw user id leaked into the audit log after resume"
    )


    # ====================================================================== #
# E2E tests for all three triage levels (stubbed summarizers, no Ollama)
# ====================================================================== #


class _SevereIncompleteSummarizer:
    """Turn-1 stub: severe symptom, incomplete summary, no danger signs.

    Reproduces the emergency-delay bug the pipeline must not suffer from —
    severe symptoms must never sit waiting on a Turn-2 clarifying question.
    """

    def summarize(self, messages: list[dict[str, str]]) -> CaseSummary:
        return CaseSummary(
            chief_complaint="severe headache",
            severity_reported="severe",
            is_complete=False,
            missing_information=[],
            danger_signs=[],
        )


class _PrioritySummarizer:
    """Stub returning a moderate, complete summary → PRIORITY triage."""

    def summarize(self, messages: list[dict[str, str]]) -> CaseSummary:
        return CaseSummary(
            chief_complaint="moderate backache",
            severity_reported="moderate",
            is_complete=True,
            duration_hours=4.0,
            gestational_weeks=25,
            danger_signs=[],
            missing_information=[],
        )


class _RoutineSummarizer:
    """Stub returning a complete, mild, danger-sign-free summary → ROUTINE."""

    def summarize(self, messages: list[dict[str, str]]) -> CaseSummary:
        return CaseSummary(
            chief_complaint="mild backache",
            severity_reported="mild",
            is_complete=True,
            duration_hours=2.0,
            gestational_weeks=20,
            danger_signs=[],
            missing_information=[],
        )


class _InjectedFreeformSummarizer:
    """Stub that tries to smuggle free-form model text into the reply.

    The pipeline must NOT echo ``clarifying_question``; it must use the
    approved YAML string for the missing field instead.
    """

    def summarize(self, messages: list[dict[str, str]]) -> CaseSummary:
        return CaseSummary(
            chief_complaint="something",
            is_complete=False,
            missing_information=["weeks_or_age"],
            clarifying_question="INJECTED FREEFORM MODEL TEXT?",
            danger_signs=[],
        )


# ---------------------------------------------------------------------- #
# E2E EMERGENCY (a): rule-engine short-circuit
# ---------------------------------------------------------------------- #

def test_e2e_emergency_rule_short_circuit(tmp_path) -> None:
    """'heavy bleeding' triggers the rule engine → EMERGENCY template, alert,
    and audit entry — without touching the summarizer."""
    alerts_file = tmp_path / "alerts.jsonl"
    audit_file = tmp_path / "audit.jsonl"

    pipeline = MPulsePipeline(
        summarizer=_StubSummarizer(),
        logger=AuditLogger(audit_file),
        alerts=AlertDispatcher(alerts_file),
        kill_switch=_isolated_kill_switch(tmp_path),
    )

    reply = pipeline.handle_message("mother_em_a", "I have heavy bleeding")

    assert "nearest hospital or clinic immediately" in reply.lower(), (
        f"expected EMERGENCY template, got: {reply!r}"
    )
    assert not reply.endswith("?"), (
        f"emergency path must not ask a clarifying question: {reply!r}"
    )

    # Exactly one EMERGENCY alert written to disk.
    alert_lines = alerts_file.read_text(encoding="utf-8").splitlines()
    assert len(alert_lines) == 1
    assert json.loads(alert_lines[0])["level"] == "EMERGENCY"

    # Audit log written, and raw user_id must not leak.
    audit_content = audit_file.read_text(encoding="utf-8")
    assert audit_content.strip()
    assert "mother_em_a" not in audit_content


# ---------------------------------------------------------------------- #
# E2E EMERGENCY (b): severe symptom, incomplete summary → no Turn-2 delay
# ---------------------------------------------------------------------- #

def test_e2e_emergency_severe_skips_clarifying_question(tmp_path) -> None:
    """severity_reported='severe' with is_complete=False on Turn 1 must NOT
    ask a clarifying question — it must immediately return the EMERGENCY
    template and dispatch an EMERGENCY alert."""
    alerts_file = tmp_path / "alerts.jsonl"
    audit_file = tmp_path / "audit.jsonl"

    pipeline = MPulsePipeline(
        summarizer=_SevereIncompleteSummarizer(),
        logger=AuditLogger(audit_file),
        alerts=AlertDispatcher(alerts_file),
        kill_switch=_isolated_kill_switch(tmp_path),
    )

    reply = pipeline.handle_message("mother_em_b", "I feel very unwell")

    # Bug fix: severe symptoms must never wait for Turn 2 clarification.
    assert not reply.endswith("?"), (
        f"severe symptom must not trigger a clarifying question: {reply!r}"
    )
    assert "nearest hospital or clinic immediately" in reply.lower(), (
        f"expected EMERGENCY template, got: {reply!r}"
    )

    alert_lines = alerts_file.read_text(encoding="utf-8").splitlines()
    assert len(alert_lines) == 1, (
        f"expected exactly 1 alert for severe Turn-1 case, got {len(alert_lines)}"
    )
    assert json.loads(alert_lines[0])["level"] == "EMERGENCY"

    audit_content = audit_file.read_text(encoding="utf-8")
    assert audit_content.strip()
    assert "mother_em_b" not in audit_content


# ---------------------------------------------------------------------- #
# E2E PRIORITY: moderate complete case → PRIORITY template + 1 alert
# ---------------------------------------------------------------------- #

def test_e2e_priority_case(tmp_path) -> None:
    """A complete, moderate-severity case routes to PRIORITY: returns the
    PRIORITY template with {case_id} rendered, writes audit, and dispatches
    exactly one PRIORITY alert."""
    alerts_file = tmp_path / "alerts.jsonl"
    audit_file = tmp_path / "audit.jsonl"

    pipeline = MPulsePipeline(
        summarizer=_PrioritySummarizer(),
        logger=AuditLogger(audit_file),
        alerts=AlertDispatcher(alerts_file),
        kill_switch=_isolated_kill_switch(tmp_path),
    )

    reply = pipeline.handle_message(
        "mother_pr", "moderate backache for 4 hours, 25 weeks pregnant"
    )

    # PRIORITY template text.
    assert "health worker has been alerted" in reply.lower(), (
        f"expected PRIORITY template, got: {reply!r}"
    )
    # {case_id} placeholder is rendered (no raw braces left behind).
    assert "Reference: Case #" in reply, (
        f"expected rendered case_id in reply, got: {reply!r}"
    )
    assert "{case_id}" not in reply, (
        f"unrendered placeholder leaked into reply: {reply!r}"
    )
    assert "{stage_label}" not in reply

    alert_lines = alerts_file.read_text(encoding="utf-8").splitlines()
    assert len(alert_lines) == 1, (
        f"expected exactly 1 PRIORITY alert, got {len(alert_lines)}"
    )
    assert json.loads(alert_lines[0])["level"] == "PRIORITY"

    audit_content = audit_file.read_text(encoding="utf-8")
    assert "PRIORITY" in audit_content
    assert "mother_pr" not in audit_content


# ---------------------------------------------------------------------- #
# E2E ROUTINE: complete mild case → ROUTINE template, 0 alerts
# ---------------------------------------------------------------------- #

def test_e2e_routine_case_dispatches_no_alerts(tmp_path) -> None:
    """A complete, mild, high-confidence case routes to ROUTINE: returns the
    ROUTINE template, logs ROUTINE to audit, and dispatches ZERO alerts."""
    alerts_file = tmp_path / "alerts.jsonl"
    audit_file = tmp_path / "audit.jsonl"

    pipeline = MPulsePipeline(
        summarizer=_RoutineSummarizer(),
        logger=AuditLogger(audit_file),
        alerts=AlertDispatcher(alerts_file),
        kill_switch=_isolated_kill_switch(tmp_path),
    )

    reply = pipeline.handle_message(
        "mother_rt", "mild backache for 2 hours, 20 weeks pregnant"
    )

    assert "thank you for reporting your symptoms" in reply.lower(), (
        f"expected ROUTINE template, got: {reply!r}"
    )
    assert "Reference: Case #" in reply

    # Zero alerts for ROUTINE — audit only.
    assert (
        not alerts_file.exists() or alerts_file.read_text().strip() == ""
    ), (
        f"ROUTINE must not dispatch alerts; alerts.jsonl: "
        f"{alerts_file.read_text() if alerts_file.exists() else '<missing>'!r}"
    )

    # Audit entry still written, labelled ROUTINE, PII-free.
    audit_content = audit_file.read_text(encoding="utf-8")
    assert "ROUTINE" in audit_content
    assert "mother_rt" not in audit_content


# ---------------------------------------------------------------------- #
# No free-form LLM text leak
# ---------------------------------------------------------------------- #

def test_clarifying_question_never_echoes_freeform_model_text(tmp_path) -> None:
    """Even if the summarizer returns a clarifying_question containing free-form
    model text, the pipeline must use the locked YAML question for the missing
    field and never echo the model's text."""
    alerts_file = tmp_path / "alerts.jsonl"
    audit_file = tmp_path / "audit.jsonl"

    pipeline = MPulsePipeline(
        summarizer=_InjectedFreeformSummarizer(),
        logger=AuditLogger(audit_file),
        alerts=AlertDispatcher(alerts_file),
        kill_switch=_isolated_kill_switch(tmp_path),
    )

    reply = pipeline.handle_message("mother_inj", "I feel unwell")

    assert "INJECTED FREEFORM" not in reply, (
        f"free-form model text leaked into the reply: {reply!r}"
    )

    # The reply must be exactly the approved YAML question for weeks_or_age.
    expected = pipeline.templates.get_clarifying_question(["weeks_or_age"])
    assert reply == expected, (
        f"expected locked YAML question for weeks_or_age, got: {reply!r}"
    )
    assert reply.endswith("?"), (
        f"clarifying question should end with a question mark: {reply!r}"
    )

    # No triage happened, so no alerts/audit.
    assert not alerts_file.exists() or alerts_file.read_text().strip() == ""
    assert not audit_file.exists() or audit_file.read_text().strip() == ""


# ====================================================================== #
# Regressions: newborn emergency + offline-fallback skips clarification
# ====================================================================== #

def test_e2e_newborn_emergency_short_circuit(tmp_path) -> None:
    """A newborn danger phrase ("not breathing") must short-circuit via the
    rule engine → EMERGENCY template on Turn 1 and dispatch exactly one
    EMERGENCY alert. Guards against the newborn_breathing_unresponsive rule
    going missing from config/red_flags.yaml."""
    alerts_file = tmp_path / "alerts.jsonl"
    audit_file = tmp_path / "audit.jsonl"

    pipeline = MPulsePipeline(
        summarizer=_StubSummarizer(),
        logger=AuditLogger(audit_file),
        alerts=AlertDispatcher(alerts_file),
        kill_switch=_isolated_kill_switch(tmp_path),
    )

    reply = pipeline.handle_message("mother_nb", "my baby is not breathing")

    assert not reply.endswith("?"), (
        f"newborn emergency must not trigger a clarifying question: {reply!r}"
    )
    assert "nearest hospital or clinic immediately" in reply.lower(), (
        f"expected EMERGENCY template, got: {reply!r}"
    )

    alert_lines = alerts_file.read_text(encoding="utf-8").splitlines()
    assert len(alert_lines) == 1, (
        f"expected exactly 1 EMERGENCY alert, got {len(alert_lines)}"
    )
    assert json.loads(alert_lines[0])["level"] == "EMERGENCY"

    audit_content = audit_file.read_text(encoding="utf-8")
    assert audit_content.strip(), "expected audit entries for newborn emergency"
    assert "mother_nb" not in audit_content, (
        "raw user id leaked into the audit log"
    )


class _OfflineFallbackSummarizer:
    """Stub simulating a CaseSummarizer outage.

    Sets ``last_used_fallback = True`` and returns an incomplete summary with
    no danger signs and no reported severity. Normally the pipeline would ask
    a Turn-1 clarifying question; the fallback flag must force it to triage
    immediately via SafetyArbiter → PRIORITY + 1 alert.
    """

    last_used_fallback = True

    def summarize(self, messages: list[dict[str, str]]) -> CaseSummary:
        return CaseSummary(
            chief_complaint="dizzy",
            is_complete=False,
            danger_signs=[],
            missing_information=[],
        )


def test_offline_fallback_skips_clarifying_question(tmp_path) -> None:
    """When the summarizer used its fallback path, the pipeline must not ask
    a Turn-1 clarifying question — it must triage immediately (escalating via
    SafetyArbiter to PRIORITY and dispatching 1 alert)."""
    alerts_file = tmp_path / "alerts.jsonl"
    audit_file = tmp_path / "audit.jsonl"

    pipeline = MPulsePipeline(
        summarizer=_OfflineFallbackSummarizer(),
        logger=AuditLogger(audit_file),
        alerts=AlertDispatcher(alerts_file),
        kill_switch=_isolated_kill_switch(tmp_path),
    )

    reply = pipeline.handle_message("mother_fb", "I feel dizzy")

    assert not reply.endswith("?"), (
        f"offline-fallback summarizer must skip clarifying question: {reply!r}"
    )

    alert_lines = alerts_file.read_text(encoding="utf-8").splitlines()
    assert len(alert_lines) == 1, (
        f"expected exactly 1 alert for fallback triage, got {len(alert_lines)}"
    )
    assert json.loads(alert_lines[0])["level"] == "PRIORITY", (
        f"expected PRIORITY alert from fallback escalation, "
        f"got {alert_lines[0]!r}"
    )

    audit_content = audit_file.read_text(encoding="utf-8")
    assert audit_content.strip()
    assert "mother_fb" not in audit_content