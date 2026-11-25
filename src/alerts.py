# src/alerts.py
"""Alert formatting and dispatch for triage decisions.

Provides a plain-text formatter for health-worker alerts and a dispatcher
that pushes alerts to Telegram (when configured) and persists every alert
to a JSONL outbox for auditing and replay.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .logger import hash_user_id
from src.schemas import ArbiterDecision, CaseSummary, RuleResult


_TELEGRAM_TIMEOUT_SECONDS = 10.0


def format_alert_message(
    user_hash: str,
    summary: CaseSummary,
    rule_result: RuleResult,
    decision: ArbiterDecision,
) -> str:
    """Build a plain-text alert message for a health worker."""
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

    lines = [
        f"[{level_name} ALERT] Case #{user_hash}",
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


class AlertDispatcher:
    """Formats, sends, and records alerts for triage decisions."""

    def __init__(self, outbox_file: str | Path = "logs/alerts.jsonl") -> None:
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self.alert_chat_id = os.getenv("ALERT_CHAT_ID", "").strip()
        self.outbox_file = Path(outbox_file)
        self.outbox_file.parent.mkdir(parents=True, exist_ok=True)

    def dispatch(
        self,
        user_id: str | int,
        summary: CaseSummary,
        rule_result: RuleResult,
        decision: ArbiterDecision,
    ) -> dict:
        """Format the alert, attempt Telegram delivery, and log to the outbox."""
        user_hash = hash_user_id(user_id)
        message = format_alert_message(
            user_hash, summary, rule_result, decision
        )

        telegram_sent = False
        telegram_error: str | None = None
        if self.bot_token and self.alert_chat_id:
            try:
                self._send_telegram(message)
                telegram_sent = True
            except urllib.error.HTTPError as exc:
                # Preserve Telegram's response body — it carries the reason.
                try:
                    body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    body = ""
                telegram_error = f"{exc} | {body}".strip(" |")
            except Exception as exc:
                telegram_error = str(exc)

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_hash": user_hash,
            "level": decision.final_level.name,
            "telegram_sent": telegram_sent,
            "telegram_error": telegram_error,
            "message": message,
        }

        with self.outbox_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        return record

    def _send_telegram(self, message: str) -> None:
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        body = json.dumps(
            {"chat_id": self.alert_chat_id, "text": message}
        ).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(
            request, timeout=_TELEGRAM_TIMEOUT_SECONDS
        ) as response:
            # urllib raises HTTPError on non-2xx, so reaching here means 2xx.
            # Drain the body so the connection closes cleanly.
            response.read()