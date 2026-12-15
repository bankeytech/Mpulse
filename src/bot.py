# src/bot.py
"""MPulse conversational pipeline.

Wires together the summarizer, rule engine, classifier, arbiter, templates,
alert dispatcher, audit logger, and kill switch into a single per-user
conversational flow that either asks one clarifying question or produces a
final triaged reply.

Safety notes:
- The deterministic rule engine always runs *before* the LLM. If a red-flag
  emergency is confirmed by rules alone (e.g. "I am bleeding heavily and
  dizzy"), the pipeline short-circuits and skips the summarizer entirely so
  the reply goes out in milliseconds rather than waiting on a local model.
- If the kill switch is engaged (operator `/pause`, or MPULSE_PAUSED env var),
  every inbound message immediately receives PAUSED_SAFETY_MESSAGE — no LLM,
  classifier, alert, or audit event fires.
- Replies are template-only: every user-facing string comes from
  config/templates.yaml via TemplateManager. Free-form model text is never
  echoed to the mother.
- Alerts are dispatched only for PRIORITY or EMERGENCY cases; ROUTINE cases
  are logged for audit but produce no alert traffic.

Includes a terminal REPL (`run_cli`) and a long-polling Telegram bot loop
(`run_telegram_polling`) that also handles CHEW callback buttons and
operator commands on the alert channel.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .alerts import AlertDispatcher
from .arbiter import SafetyArbiter
from .classifier import TriageClassifier
from .kill_switch import KillSwitch, PAUSED_SAFETY_MESSAGE
from .logger import AuditLogger, hash_user_id
from src.schemas import CaseSummary, TriageLevel
from .rules import RuleEngine
from .summarizer import CaseSummarizer
from .templates import TemplateManager


# Fixed whitelist mapping a normalized stage label to the phrase substituted
# into the triage template's {stage_label} placeholder. Keeps us from ever
# echoing raw model text into a reply.
_STAGE_LABELS = {
    "pregnancy": "your pregnancy",
    "after birth": "care after birth",
    "baby": "your baby",
    "unknown": "your symptoms",
}

# Levels for which we dispatch an alert to the CHEW channel.
_ALERT_LEVELS = frozenset({TriageLevel.PRIORITY, TriageLevel.EMERGENCY})

# Sent when something unexpected breaks on our side. Must still direct a mother
# in danger to care — a generic "please try again" is a health-safety risk.
_SAFETY_ERROR_MESSAGE = (
    "We could not process your message right now. If you have danger signs "
    "such as heavy bleeding, severe headache, blurred vision, convulsions, "
    "reduced baby movement, or high fever, please go to the nearest hospital "
    "or clinic immediately."
)

# Shortened long-poll: 5s server timeout + 10s buffer = 15s. Keeps the loop
# responsive enough that overdue re-alerts fire within a few seconds of SLA
# expiry, and CHEW button taps are acknowledged promptly.
_TELEGRAM_POLL_TIMEOUT_SECONDS = 15  # read timeout, buffer over the 5s long-poll
_TELEGRAM_LONG_POLL_SECONDS = 5      # server-side getUpdates timeout
_TELEGRAM_SEND_TIMEOUT_SECONDS = 10
_TELEGRAM_ERROR_BACKOFF_SECONDS = 3.0


# ---------------------------------------------------------------------- #
# Minimal zero-dependency .env loader
# ---------------------------------------------------------------------- #

def load_dotenv(path: str = ".env") -> None:
    """Seed os.environ from a KEY=VALUE .env file, if present.

    Only sets variables that are not already present (via os.environ.setdefault)
    so real environment variables — exported by the shell, a systemd unit, or a
    container runtime — always take precedence over the file. Strips a single
    pair of matching single or double quotes from values. Ignores blank lines,
    comment lines starting with '#', and lines without an '='.
    """
    env_path = Path(path)
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


class MPulsePipeline:
    """Coordinates the MPulse components for a single user-facing conversation."""

    def __init__(
        self,
        rules: RuleEngine | None = None,
        summarizer: CaseSummarizer | None = None,
        classifier: TriageClassifier | None = None,
        arbiter: SafetyArbiter | None = None,
        templates: TemplateManager | None = None,
        alerts: AlertDispatcher | None = None,
        logger: AuditLogger | None = None,
        kill_switch: KillSwitch | None = None,
        max_user_turns: int = 2,
    ) -> None:
        self.rules = rules or RuleEngine()
        self.summarizer = summarizer or CaseSummarizer()
        self.classifier = classifier or TriageClassifier()
        self.arbiter = arbiter or SafetyArbiter()
        self.templates = templates or TemplateManager()
        self.alerts = alerts or AlertDispatcher()
        self.logger = logger or AuditLogger()
        self.kill_switch = kill_switch or KillSwitch()
        self.max_user_turns = max_user_turns

        # str(user_id) -> list of {"role": ..., "content": ...} messages.
        self._sessions: dict[str, list[dict[str, str]]] = {}

    # ------------------------------------------------------------------ #
    # Core conversation handler
    # ------------------------------------------------------------------ #

    def handle_message(self, user_id: str | int, text: str) -> str:
        """Process one inbound message and return the bot's reply."""
        # ---- Kill switch: short-circuit EVERYTHING while paused ----
        # Checked before /start too, so a paused bot still warns mothers
        # rather than silently dropping the message.
        if self.kill_switch.is_paused():
            return PAUSED_SAFETY_MESSAGE

        session_key = str(user_id)

        # ---- Session reset: /start or blank text ----
        stripped = (text or "").strip()
        if not stripped or stripped.lower() == "/start":
            self._sessions.pop(session_key, None)
            return self.templates.get_named("CHECK_IN")

        session = self._sessions.setdefault(session_key, [])
        session.append({"role": "user", "content": text})

        # Turn accounting + the accumulated user text used by the rule engine.
        user_turns = sum(1 for m in session if m.get("role") == "user")
        combined_user_text = "\n".join(
            m["content"] for m in session if m.get("role") == "user"
        )

        # ---- Pre-LLM emergency short-circuit ----
        initial_rule = self.rules.evaluate(combined_user_text, danger_signs=[])

        if initial_rule.triggered and initial_rule.level == TriageLevel.EMERGENCY:
            summary = CaseSummary(
                chief_complaint=text.strip() or "unspecified symptom",
                danger_signs=list(initial_rule.matched_rules),
                is_complete=True,
            )
            rule_result = initial_rule
        else:
            # Step 1 — Summarize the conversation.
            summary = self.summarizer.summarize(session)

            # Step 2 — Rule engine, now enriched with LLM-extracted danger signs.
            rule_result = self.rules.evaluate(
                combined_user_text, danger_signs=summary.danger_signs
            )

            # Step 3 — Ask a clarifying question when it's safe and useful.
            # Never delay a severe symptom for a Turn-2 clarification: the
            # clinician needs that report now, not after a question round-trip.
            # Also skip the question when the summarizer fell back (e.g. LLM
            # outage): we can't trust the incompleteness signal, so route
            # straight to SafetyArbiter → PRIORITY/EMERGENCY triage instead of
            # asking the mother a question we might not correctly interpret.
            should_ask = (
                not rule_result.triggered
                and not summary.danger_signs
                and not summary.is_complete
                and (summary.severity_reported or "").strip().lower() != "severe"
                and not getattr(self.summarizer, "last_used_fallback", False)
                and user_turns < self.max_user_turns
            )
            if should_ask:
                # Locked to approved YAML strings — never echo free-form model
                # text. TemplateManager picks the question for the first
                # recognized missing field, falling back to CLARIFYING_QUESTIONS
                # ["default"].
                question = self.templates.get_clarifying_question(
                    summary.missing_information
                )
                session.append({"role": "assistant", "content": question})
                return question

        # Step 4 — Final triage: classifier → arbiter → log → alert → template.
        classifier_result = self.classifier.classify(summary)
        decision = self.arbiter.decide(
            rule_result,
            classifier_result,
            is_unclear=not summary.is_complete,
        )

        self.logger.log_triage_event(
            user_id, rule_result, classifier_result, decision, summary
        )

        # Only PRIORITY+ cases generate alert traffic. ROUTINE is audited but
        # silent on the CHEW channel.
        alert_record = (
            self.alerts.dispatch(user_id, summary, rule_result, decision)
            if decision.final_level in _ALERT_LEVELS
            else None
        )

        # Map the summary's stage through a fixed whitelist so we never echo
        # raw model text into a mother-facing reply.
        raw_stage = getattr(summary, "stage", None)
        stage = (
            raw_stage.strip().lower()
            if isinstance(raw_stage, str) and raw_stage.strip()
            else "unknown"
        )
        stage_label = _STAGE_LABELS.get(stage, _STAGE_LABELS["unknown"])

        # Extract the case_id the alert dispatcher assigned (if any). Falls
        # back to "logged" for ROUTINE cases or if the dispatcher didn't
        # return a structured record.
        if isinstance(alert_record, dict):
            case_id = alert_record.get("case_id", "logged")
        else:
            case_id = "logged"

        reply = self.templates.render_triage(
            decision.final_level,
            case_id=case_id,
            stage_label=stage_label,
        )

        # Reset the session so the next symptom report starts fresh.
        self._sessions.pop(session_key, None)
        return reply


# ---------------------------------------------------------------------- #
# Terminal REPL
# ---------------------------------------------------------------------- #

def run_cli(pipeline: MPulsePipeline | None = None) -> None:
    """Simple terminal loop for local testing."""
    pipeline = pipeline or MPulsePipeline()
    while True:
        try:
            user_input = input("Mother: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_input.strip().lower() in {"quit", "exit"}:
            break

        try:
            reply = pipeline.handle_message("cli_user", user_input)
        except Exception as exc:  # noqa: BLE001 — keep the REPL alive
            reply = f"(internal error: {exc})"
        print("MPulse: " + reply)


# ---------------------------------------------------------------------- #
# Telegram long-polling bot
# ---------------------------------------------------------------------- #

def run_telegram_polling(
    pipeline: MPulsePipeline | None = None,
    token: str | None = None,
) -> None:
    """Long-poll Telegram's getUpdates endpoint and reply to each message.

    Handles three update shapes:
      * Mother chat messages  → pipeline.handle_message(...)
      * CHEW channel commands → /pause, /resume, /status (authorized chats only)
      * CHEW button callbacks → tracker.apply_callback + channel update

    On every tick (even when there are no new updates) the loop also checks the
    alert tracker for SLA-overdue cases and fires re-alerts.
    """
    pipeline = pipeline or MPulsePipeline()
    token = (token or os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()

    if not token:
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN is not set. Export it or pass token= explicitly."
        )

    base = f"https://api.telegram.org/bot{token}"
    offset = 0

    while True:
        # ---- SLA watchdog: fire re-alerts for overdue cases ----
        # Runs every tick regardless of whether updates is empty.
        _check_overdue_cases(pipeline)

        try:
            updates = _telegram_get_updates(
                base, offset, _TELEGRAM_POLL_TIMEOUT_SECONDS
            )
        except Exception as exc:  # noqa: BLE001 — never crash the loop
            # Back off before retrying: without this, a dropped Wi-Fi would
            # spin this loop thousands of times per second, hammering the API
            # (and getting rate-limited) the moment the network returns.
            print(f"[telegram] getUpdates failed: {exc}; retrying in "
                  f"{_TELEGRAM_ERROR_BACKOFF_SECONDS:g}s")
            time.sleep(_TELEGRAM_ERROR_BACKOFF_SECONDS)
            continue

        for update in updates:
            update_id = update.get("update_id")
            if update_id is not None:
                offset = update_id + 1

            # ---- CHEW button callback ----
            cq = update.get("callback_query")
            if cq:
                _handle_callback_query(base, pipeline, cq)
                continue

            message = update.get("message") or {}
            chat = message.get("chat") or {}
            chat_id = chat.get("id")
            text = message.get("text")

            if chat_id is None or not isinstance(text, str):
                continue

            # ---- CHEW channel commands ----
            # Authorized chats are the CHEW/alert channel: parse /pause,
            # /resume, /status, and ignore anything else (group chatter,
            # forwarded mother messages, etc.) rather than feeding it to the
            # triage pipeline.
            if pipeline.kill_switch.is_authorized(chat_id):
                try:
                    _handle_chew_command(base, pipeline, chat_id, text)
                except Exception as exc:  # noqa: BLE001 — keep the bot responding
                    print(f"[telegram] CHEW command error: {exc}")
                continue

            # ---- Mother chat → triage pipeline ----
            try:
                reply = pipeline.handle_message(chat_id, text)
            except Exception as exc:  # noqa: BLE001 — keep the bot responding
                # Even on internal failure, direct a mother in danger to care.
                reply = _SAFETY_ERROR_MESSAGE
                print(
                    f"[telegram] pipeline error for chat "
                    f"{hash_user_id(chat_id)}: {exc}"
                )

            try:
                _telegram_send_message(
                    base, chat_id, reply, _TELEGRAM_SEND_TIMEOUT_SECONDS
                )
            except Exception as exc:  # noqa: BLE001 — log and keep polling
                print(
                    f"[telegram] sendMessage failed for chat "
                    f"{hash_user_id(chat_id)}: {exc}"
                )


# ---------------------------------------------------------------------- #
# Overdue-case watchdog
# ---------------------------------------------------------------------- #

def _check_overdue_cases(pipeline: MPulsePipeline) -> None:
    """Fire re-alerts for any case whose SLA timer has expired."""
    tracker = getattr(pipeline.alerts, "tracker", None)
    if tracker is None or not hasattr(tracker, "get_overdue_cases"):
        return

    try:
        overdue = tracker.get_overdue_cases()
    except Exception as exc:  # noqa: BLE001 — watchdog must not crash the loop
        print(f"[telegram] get_overdue_cases failed: {exc}")
        return

    for case in overdue or []:
        try:
            pipeline.alerts.send_realert(case)
        except Exception as exc:  # noqa: BLE001
            print(
                f"[telegram] send_realert failed for case "
                f"{getattr(case, 'case_id', '?')}: {exc}"
            )


# ---------------------------------------------------------------------- #
# CHEW callback handling
# ---------------------------------------------------------------------- #

def _handle_callback_query(
    base_url: str, pipeline: MPulsePipeline, cq: dict[str, Any]
) -> None:
    """Handle a CHEW tapping Acknowledge / Called mother / Referred / Resolved."""
    cq_id = cq.get("id")
    data = cq.get("data")
    from_id = (cq.get("from") or {}).get("id")
    msg_chat_id = ((cq.get("message") or {}).get("chat") or {}).get("id")

    # ---- Authorization gate: silently refuse non-CHEW chats ----
    if not pipeline.kill_switch.is_authorized(msg_chat_id):
        try:
            _telegram_answer_callback(
                base_url, cq_id, "Unauthorized", _TELEGRAM_SEND_TIMEOUT_SECONDS
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[telegram] answerCallbackQuery failed: {exc}")
        return

    if not data:
        try:
            _telegram_answer_callback(
                base_url, cq_id, "No action", _TELEGRAM_SEND_TIMEOUT_SECONDS
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[telegram] answerCallbackQuery failed: {exc}")
        return

    # ---- Apply the transition ----
    try:
        case, confirmation = pipeline.alerts.tracker.apply_callback(
            data, actor_id=from_id
        )
    except ValueError as exc:
        # Stale button, already-resolved case, malformed data, etc. Tell the
        # operator what happened without crashing the loop.
        try:
            _telegram_answer_callback(
                base_url,
                cq_id,
                f"Invalid action: {exc}",
                _TELEGRAM_SEND_TIMEOUT_SECONDS,
            )
        except Exception as exc2:  # noqa: BLE001
            print(f"[telegram] answerCallbackQuery failed: {exc2}")
        return
    except Exception as exc:  # noqa: BLE001 — keep the bot responding
        print(f"[telegram] apply_callback error: {exc}")
        try:
            _telegram_answer_callback(
                base_url,
                cq_id,
                "Error processing action",
                _TELEGRAM_SEND_TIMEOUT_SECONDS,
            )
        except Exception as exc2:  # noqa: BLE001
            print(f"[telegram] answerCallbackQuery failed: {exc2}")
        return

    # ---- Acknowledge the tap with the tracker's confirmation text ----
    try:
        _telegram_answer_callback(
            base_url, cq_id, confirmation, _TELEGRAM_SEND_TIMEOUT_SECONDS
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[telegram] answerCallbackQuery failed: {exc}")

    # ---- Post a short visible update in the CHEW channel ----
    if msg_chat_id is not None:
        update_text = (
            f"Updated Case #{getattr(case, 'case_id', '?')}: "
            f"{getattr(case, 'status', '?')} "
            f"(by #{hash_user_id(from_id)})"
        )
        try:
            _telegram_send_message(
                base_url, msg_chat_id, update_text, _TELEGRAM_SEND_TIMEOUT_SECONDS
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[telegram] sendMessage (callback update) failed: {exc}")


# ---------------------------------------------------------------------- #
# CHEW channel commands
# ---------------------------------------------------------------------- #

def _handle_chew_command(
    base_url: str, pipeline: MPulsePipeline, chat_id: int | str, text: str
) -> None:
    """Process /pause, /resume, /status from an authorized CHEW chat.

    Any other message from an authorized chat is deliberately ignored — it is
    group chatter, not a mother's symptom report.
    """
    parts = text.strip().split()
    if not parts:
        return
    # Telegram groups sometimes append "@botname" to commands.
    cmd = parts[0].lower().split("@", 1)[0]

    if cmd == "/pause":
        pipeline.kill_switch.pause(chat_id)
        reply = (
            "MPulse automated triage PAUSED. "
            "Mothers will receive the emergency safety notice."
        )
    elif cmd == "/resume":
        resumed = pipeline.kill_switch.resume(chat_id)
        if resumed:
            reply = "MPulse automated triage RESUMED."
        else:
            reply = (
                "MPulse automated triage is still PAUSED "
                "(MPULSE_PAUSED env var is forcing pause)."
            )
    elif cmd == "/status":
        paused = pipeline.kill_switch.is_paused()
        pending = _count_pending_cases(pipeline)
        state = "PAUSED" if paused else "ACTIVE"
        reply = f"MPulse status: {state}. Pending cases: {pending}."
    else:
        # Not a recognized command — ignore rather than feed to triage.
        return

    try:
        _telegram_send_message(
            base_url, chat_id, reply, _TELEGRAM_SEND_TIMEOUT_SECONDS
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[telegram] sendMessage (CHEW command) failed: {exc}")


def _count_pending_cases(pipeline: MPulsePipeline) -> int:
    """Best-effort count of PENDING cases in the alert tracker."""
    tracker = getattr(pipeline.alerts, "tracker", None)
    if tracker is None:
        return 0

    if hasattr(tracker, "get_pending_cases"):
        try:
            return len(tracker.get_pending_cases())
        except Exception:  # noqa: BLE001
            pass

    all_cases = getattr(tracker, "cases", None)
    if all_cases is None:
        return 0

    cases_iter = all_cases.values() if isinstance(all_cases, dict) else all_cases
    return sum(
        1 for c in cases_iter if getattr(c, "status", None) == "PENDING"
    )


# ---------------------------------------------------------------------- #
# Telegram HTTP helpers
# ---------------------------------------------------------------------- #

def _telegram_get_updates(
    base_url: str, offset: int, read_timeout: float
) -> list[dict[str, Any]]:
    url = (
        f"{base_url}/getUpdates"
        f"?timeout={_TELEGRAM_LONG_POLL_SECONDS}&offset={offset}"
    )
    with urllib.request.urlopen(url, timeout=read_timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not payload.get("ok", False):
        raise RuntimeError(f"getUpdates not ok: {payload!r}")
    return payload.get("result", []) or []


def _telegram_send_message(
    base_url: str, chat_id: int | str, text: str, timeout: float
) -> None:
    url = f"{base_url}/sendMessage"
    body = json.dumps({"chat_id": chat_id, "text": text}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response.read()


def _telegram_answer_callback(
    base_url: str, callback_query_id: str | None, text: str, timeout: float
) -> None:
    if not callback_query_id:
        return
    url = f"{base_url}/answerCallbackQuery"
    body = json.dumps(
        {"callback_query_id": callback_query_id, "text": text}
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response.read()


# ---------------------------------------------------------------------- #
# Entry point
# ---------------------------------------------------------------------- #

if __name__ == "__main__":
    load_dotenv()
    if os.getenv("TELEGRAM_BOT_TOKEN", "").strip():
        run_telegram_polling()
    else:
        run_cli()