# tests/test_pipeline.py
"""Unit tests for the MPulse pipeline and its core safety guarantees.

Covers six properties that must never regress:
  1. The arbiter never downgrades a rule-engine hit.
  2. The arbiter escalates low-confidence classifier output.
  3. The summarizer scrubs forbidden reassurance phrases.
  4. The pipeline short-circuits emergencies and multi-turn triages PII-free.
  5. The rule engine routes unqualified "bleeding" to PRIORITY.
  6. The summarizer nulls out hallucinated numbers with no textual anchor.
"""

from __future__ import annotations

import json

from src.alerts import AlertDispatcher
from src.arbiter import SafetyArbiter
from src.bot import MPulsePipeline
from src.logger import AuditLogger
from src.schemas import CaseSummary, ClassifierResult, RuleResult, TriageLevel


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