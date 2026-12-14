# src/alerts.py
"""Alert formatting and dispatch for triage decisions.

Provides:
  * a plain-text formatter for health-worker alerts;
  * a Telegram inline keyboard builder for CHEW status updates;
  * AlertCase + CaseAlertTracker for per-case acknowledgement tracking and
    re-alert scheduling;
  * AlertDispatcher that pushes alerts to Telegram (when configured) and
    persists every alert (and re-alert) to a JSONL outbox for auditing.

⚠️ Health-safety warning: this module formats and delivers alerts. It does
not make the underlying triage safe. The classifier is synthetic-data-only;
the arbiter is the load-bearing safety layer. Real-world clinical validation
is required before deployment.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .logger import hash_user_id
from src.schemas import (
    ArbiterDecision,
    CaseSummary,
    RuleResult,
    TriageLevel,
)


_TELEGRAM_TIMEOUT_SECONDS = 10.0

# Callback action → resulting case status.
CHEW_STATUS_ACTIONS: dict[str, str] = {
    "ack": "ACKNOWLEDGED",
    "called": "CALLED",
    "referred": "REFERRED",
    "resolved": "RESOLVED",
}


# ---- Telegram inline keyboard ---------------------------------------------

def build_chew_keyboard(case_id: str) -> dict:
    """Return a Telegram reply_markup dict with 4 inline buttons in 2×2.

    ``callback_data`` is ``"<action>:<case_id>"`` (e.g. ``"ack:a1b2c3d4"``),
    matching the keys of :data:`CHEW_STATUS_ACTIONS`.
    """
    return {
        "inline_keyboard": [
            [
                {"text": "Acknowledge", "callback_data": f"ack:{case_id}"},
                {"text": "Called mother", "callback_data": f"called:{case_id}"},
            ],
            [
                {"text": "Referred", "callback_data": f"referred:{case_id}"},
                {"text": "Resolved", "callback_data": f"resolved:{case_id}"},
            ],
        ]
    }


# ---- Alert message formatter ----------------------------------------------

def format_alert_message(
    user_hash: str,
    summary: CaseSummary,
    rule_result: RuleResult,
    decision: ArbiterDecision,
    case_id: Optional[str] = None,
) -> str:
    """Build a plain-text alert message for a health worker.

    ``case_id`` is optional so existing callers keep working; when provided
    it is appended to the header line so the health worker can cross-check
    the id against the inline keyboard.
    """
    level_name = decision.final_level.name

    gestational_weeks = (
        summary.gestational_weeks
        if summary.gestational_weeks is not None
        else "Unknown"
    )
    duration_hours = (
        summary.duration_hours
        if summary.duration_hours is not None
        else "Unknown"
    )
    severity = summary.severity_reported or "Unknown"

    matched_rules = ", ".join(rule_result.matched_rules) or "None"
    danger_signs = ", ".join(summary.danger_signs) or "None"

    header = f"[{level_name} ALERT] Case #{user_hash}"
    if case_id:
        header = f"{header} (id: {case_id})"

    lines = [
        header,
        "",
        f"Chief complaint: {summary.chief_complaint}",
        f"Gestational weeks: {gestational_weeks}",
        f"Duration hours: {duration_hours}",
        f"Reported severity: {severity}",
        "",
        f"Red-flag rules hit: {matched_rules}",
        f"Danger signs: {danger_signs}",
        "",
        f"Arbiter reason: {decision.reason}",
    ]
    return "\n".join(lines)


# ---- Per-case tracking ----------------------------------------------------

@dataclass
class AlertCase:
    """One alert case tracked by :class:`CaseAlertTracker`."""
    case_id: str
    user_hash: str
    level: TriageLevel
    status: str = "PENDING"
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    last_alerted_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    ack_timeout_seconds: Optional[float] = None
    realert_count: int = 0
    max_realerts: int = 3
    telegram_message_id: Optional[int] = None
    history: list[dict] = field(default_factory=list)


class CaseAlertTracker:
    """Track alert cases and surface those that need re-alerting.

    Every public method accepts ``now=`` (``Optional[datetime]``) so callers
    and tests can simulate elapsed time without sleeping.

    Default acknowledgement timeouts come from env vars
    ``EMERGENCY_ACK_TIMEOUT_SECONDS`` (default ``30.0``) and
    ``PRIORITY_ACK_TIMEOUT_SECONDS`` (default ``60.0``).
    ``ROUTINE`` gets ``ack_timeout_seconds=None`` — no urgent re-alert timer.

    ⚠️ State is IN-MEMORY ONLY (``self._cases``). This is fine for the demo
    and for unit tests, but in cloud production a container restart / deploy
    would drop every PENDING case and stop all pending re-alert timers —
    i.e. unacknowledged EMERGENCIES could silently go un-chased. For real
    deployment, persist pending cases (status, timeouts, ``last_alerted_at``,
    ``realert_count``) to Redis or Postgres so the re-alert scheduler can
    resume across restarts. Do this BEFORE any clinical use.
    """

    def __init__(
        self,
        emergency_timeout: Optional[float] = None,
        priority_timeout: Optional[float] = None,
    ) -> None:
        self._emergency_timeout = (
            float(os.getenv("EMERGENCY_ACK_TIMEOUT_SECONDS", "30.0"))
            if emergency_timeout is None
            else float(emergency_timeout)
        )
        self._priority_timeout = (
            float(os.getenv("PRIORITY_ACK_TIMEOUT_SECONDS", "60.0"))
            if priority_timeout is None
            else float(priority_timeout)
        )
        self._cases: dict[str, AlertCase] = {}

    # -- internal --------------------------------------------------------
    def _timeout_for(self, level: TriageLevel) -> Optional[float]:
        if level == TriageLevel.EMERGENCY:
            return self._emergency_timeout
        if level == TriageLevel.PRIORITY:
            return self._priority_timeout
        return None  # ROUTINE

    # -- public API ------------------------------------------------------
    def register(
        self,
        case_id: str,
        user_hash: str,
        level: TriageLevel,
        now: Optional[datetime] = None,
        telegram_message_id: Optional[int] = None,
    ) -> AlertCase:
        """Create and store a new :class:`AlertCase`."""
        if not isinstance(level, TriageLevel):
            level = TriageLevel(level)
        ts = now if now is not None else datetime.now(timezone.utc)

        case = AlertCase(
            case_id=case_id,
            user_hash=user_hash,
            level=level,
            status="PENDING",
            created_at=ts,
            last_alerted_at=ts,
            ack_timeout_seconds=self._timeout_for(level),
            realert_count=0,
            max_realerts=3,
            telegram_message_id=telegram_message_id,
            history=[],
        )
        self._cases[case_id] = case
        return case

    def apply_callback(
        self,
        callback_data: str,
        actor_id: str | int,
        now: Optional[datetime] = None,
    ) -> tuple[AlertCase, str]:
        """Parse ``"<action>:<case_id>"``, update the case, append history.

        Returns ``(case, short_confirmation)``. Raises ``ValueError`` on
        malformed ``callback_data``, unknown action, or unknown ``case_id``.
        """
        ts = now if now is not None else datetime.now(timezone.utc)

        if not isinstance(callback_data, str) or ":" not in callback_data:
            raise ValueError(
                f"Malformed callback_data (expected '<action>:<case_id>'): "
                f"{callback_data!r}"
            )
        action, _, case_id = callback_data.partition(":")
        if action not in CHEW_STATUS_ACTIONS:
            raise ValueError(
                f"Unknown action {action!r}; expected one of "
                f"{sorted(CHEW_STATUS_ACTIONS)}"
            )
        if not case_id or case_id not in self._cases:
            raise ValueError(f"Unknown case_id {case_id!r}")

        case = self._cases[case_id]
        new_status = CHEW_STATUS_ACTIONS[action]
        case.status = new_status
        case.history.append(
            {
                "status": new_status,
                # Never store raw actor_id — only its hash.
                "actor_hash": hash_user_id(actor_id),
                "timestamp": ts.isoformat(),
            }
        )
        return case, f"Case {case_id} marked as {new_status}"

    def get_overdue_cases(
        self,
        now: Optional[datetime] = None,
    ) -> list[AlertCase]:
        """Return cases that need a re-alert right now.

        A case is overdue when ALL of the following hold:
          * ``status == "PENDING"``
          * ``ack_timeout_seconds`` is set
          * ``realert_count < max_realerts``
          * ``(now - last_alerted_at).total_seconds() >= ack_timeout_seconds``
        """
        ts = now if now is not None else datetime.now(timezone.utc)
        overdue: list[AlertCase] = []
        for case in self._cases.values():
            if case.status != "PENDING":
                continue
            if case.ack_timeout_seconds is None:
                continue
            if case.realert_count >= case.max_realerts:
                continue
            elapsed = (ts - case.last_alerted_at).total_seconds()
            if elapsed >= case.ack_timeout_seconds:
                overdue.append(case)
        return overdue

    def mark_realerted(
        self,
        case_id: str,
        now: Optional[datetime] = None,
    ) -> AlertCase:
        """Increment ``realert_count`` and update ``last_alerted_at``."""
        if case_id not in self._cases:
            raise ValueError(f"Unknown case_id {case_id!r}")
        ts = now if now is not None else datetime.now(timezone.utc)
        case = self._cases[case_id]
        case.realert_count += 1
        case.last_alerted_at = ts
        return case

    def get_pending_cases(self) -> list[AlertCase]:          
        """Return every case currently in PENDING status."""    
        return [c for c in self._cases.values()                
                if c.status == "PENDING"]                       



# ---- Dispatcher ----------------------------------------------------------

class AlertDispatcher:
    """Formats, sends, and records alerts for triage decisions.

    ⚠️ Cloud state note: ``self.tracker`` holds ``_cases`` in RAM. A
    container restart or redeploy drops every PENDING case and its re-alert
    timer. See :class:`CaseAlertTracker` for the persistence guidance
    (Redis/Postgres) — required before any real deployment.
    """

    def __init__(
        self,
        outbox_file: str | Path = "logs/alerts.jsonl",
        tracker: Optional[CaseAlertTracker] = None,
    ) -> None:
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self.alert_chat_id = os.getenv("ALERT_CHAT_ID", "").strip()
        self.outbox_file = Path(outbox_file)
        self.outbox_file.parent.mkdir(parents=True, exist_ok=True)
        self.tracker = tracker if tracker is not None else CaseAlertTracker()

    # -- outbox -----------------------------------------------------------
    def _append_outbox(self, record: dict) -> None:
        """Append one JSON record to the outbox file (DRY helper).

        Used by both :meth:`dispatch` and :meth:`send_realert` so the
        serialization/encoding/newline policy lives in exactly one place.
        """
        with self.outbox_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    # -- public API -------------------------------------------------------
    def dispatch(
        self,
        user_id: str | int,
        summary: CaseSummary,
        rule_result: RuleResult,
        decision: ArbiterDecision,
    ) -> dict:
        """Format alert, attempt Telegram delivery, log to outbox, register."""
        user_hash = hash_user_id(user_id)
        case_id = uuid.uuid4().hex[:8]
        message = format_alert_message(
            user_hash, summary, rule_result, decision, case_id=case_id,
        )

        telegram_sent, telegram_message_id, telegram_error = (
            self._send_telegram_safe(
                message, reply_markup=build_chew_keyboard(case_id),
            )
        )

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "case_id": case_id,
            "user_hash": user_hash,
            "level": decision.final_level.name,
            "telegram_sent": telegram_sent,
            "telegram_error": telegram_error,
            "message": message,
        }

        self._append_outbox(record)

        self.tracker.register(
            case_id=case_id,
            user_hash=user_hash,
            level=decision.final_level,
            telegram_message_id=telegram_message_id,
        )
        return record

    def send_realert(
        self,
        case: AlertCase,
        now: Optional[datetime] = None,
    ) -> dict:
        """Send a re-alert for an unacknowledged case and log it."""
        ts = now if now is not None else datetime.now(timezone.utc)
        next_number = case.realert_count + 1
        message = (
            f"[RE-ALERT #{next_number}] Case #{case.case_id} "
            f"({case.level.name}) STILL UNACKNOWLEDGED!"
        )

        telegram_sent, _, telegram_error = self._send_telegram_safe(
            message, reply_markup=build_chew_keyboard(case.case_id),
        )

        record = {
            "timestamp": ts.isoformat(),
            "case_id": case.case_id,
            "user_hash": case.user_hash,
            "level": case.level.name,
            "realert_number": next_number,
            "telegram_sent": telegram_sent,
            "telegram_error": telegram_error,
            "message": message,
        }

        self._append_outbox(record)

        self.tracker.mark_realerted(case.case_id, now=ts)
        return record

    # -- Telegram plumbing ------------------------------------------------
    def _send_telegram_safe(
        self,
        message: str,
        reply_markup: Optional[dict] = None,
    ) -> tuple[bool, Optional[int], Optional[str]]:
        """Attempt to send; never raises. Returns ``(sent, message_id, error)``.

        Two layers of failure detection:
          1. ``urllib.request.urlopen`` raises ``HTTPError`` on 4xx/5xx — the
             normal case for Telegram errors.
          2. Some Telegram responses arrive as HTTP 200 with
             ``{"ok": false, "description": "..."}``. We therefore also
             inspect the parsed body and treat ``ok is False`` as a failure —
             otherwise we would log the alert as sent when Telegram actually
             rejected it (bad chat_id, revoked token, message too long, …).
        """
        if not (self.bot_token and self.alert_chat_id):
            return False, None, None
        try:
            response = self._send_telegram(message, reply_markup=reply_markup)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            return False, None, f"{exc} | {body}".strip(" |")
        except Exception as exc:
            return False, None, str(exc)

        # Application-level error: HTTP 2xx but Telegram says ok=false.
        if response.get("ok") is False:
            description = response.get("description") or "ok=false"
            return False, None, f"Telegram API error: {description}"

        # Success path: extract result.message_id if present.
        msg_id: Optional[int] = None
        result = response.get("result")
        if isinstance(result, dict):
            raw_id = result.get("message_id")
            if isinstance(raw_id, int):
                msg_id = raw_id
        return True, msg_id, None

    def _send_telegram(
        self,
        message: str,
        reply_markup: Optional[dict] = None,
    ) -> dict:
        """Send a message via Telegram; return the parsed JSON response.

        Raises on network/HTTP errors (callers go through
        :meth:`_send_telegram_safe`). On a malformed JSON body, returns ``{}``
        so the caller can still record success/failure without crashing.
        """
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload: dict = {"chat_id": self.alert_chat_id, "text": message}
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(
            request, timeout=_TELEGRAM_TIMEOUT_SECONDS
        ) as response:
            raw = response.read()
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}