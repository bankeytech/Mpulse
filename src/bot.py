# src/bot.py
"""MPulse conversational pipeline.

Wires together the summarizer, rule engine, classifier, arbiter, templates,
alert dispatcher, and audit logger into a single per-user conversational flow
that either asks one clarifying question or produces a final triaged reply.

Safety note: the deterministic rule engine always runs *before* the LLM. If a
red-flag emergency is confirmed by rules alone (e.g. "I am bleeding heavily
and dizzy"), the pipeline short-circuits and skips the summarizer entirely so
the reply goes out in milliseconds rather than waiting on a local model.

Includes a terminal REPL (`run_cli`) and a long-polling Telegram bot loop
(`run_telegram_polling`).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from .alerts import AlertDispatcher
from .arbiter import SafetyArbiter
from .classifier import TriageClassifier
from .logger import AuditLogger
from src.schemas import CaseSummary, TriageLevel
from .rules import RuleEngine
from .summarizer import CaseSummarizer
from .templates import TemplateManager


_DEFAULT_CLARIFYING_QUESTION = (
    "Could you tell me how long you have had this symptom and how severe it feels?"
)

_WELCOME_MESSAGE = (
    "Hello, I'm MPulse, your maternal health assistant. "
    "Please describe your symptoms in your own words — for example, what you "
    "are feeling, how long it has been going on, and how many weeks pregnant "
    "you are. If anything feels very wrong, say so clearly."
)

_TELEGRAM_POLL_TIMEOUT_SECONDS = 35  # slight buffer over the 25s long-poll
_TELEGRAM_SEND_TIMEOUT_SECONDS = 10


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
        max_user_turns: int = 2,
    ) -> None:
        self.rules = rules or RuleEngine()
        self.summarizer = summarizer or CaseSummarizer()
        self.classifier = classifier or TriageClassifier()
        self.arbiter = arbiter or SafetyArbiter()
        self.templates = templates or TemplateManager()
        self.alerts = alerts or AlertDispatcher()
        self.logger = logger or AuditLogger()
        self.max_user_turns = max_user_turns

        # str(user_id) -> list of {"role": ..., "content": ...} messages.
        self._sessions: dict[str, list[dict[str, str]]] = {}

    # ------------------------------------------------------------------ #
    # Core conversation handler
    # ------------------------------------------------------------------ #

    def handle_message(self, user_id: str | int, text: str) -> str:
        """Process one inbound message and return the bot's reply."""
        session_key = str(user_id)

        # ---- Session reset: /start or blank text ----
        # Either signal means "begin fresh" — drop any half-finished
        # conversation and prompt the mother to describe her symptoms.
        stripped = (text or "").strip()
        if not stripped or stripped.lower() == "/start":
            self._sessions.pop(session_key, None)
            return _WELCOME_MESSAGE

        session = self._sessions.setdefault(session_key, [])
        session.append({"role": "user", "content": text})

        # Turn accounting + the accumulated user text used by the rule engine.
        user_turns = sum(1 for m in session if m.get("role") == "user")
        combined_user_text = "\n".join(
            m["content"] for m in session if m.get("role") == "user"
        )

        # ---- Pre-LLM emergency short-circuit ----
        # Deterministic regex check first: costs milliseconds and must never be
        # queued behind a 15s local model timeout when a mother is bleeding.
        initial_rule = self.rules.evaluate(combined_user_text, danger_signs=[])

        if initial_rule.triggered and initial_rule.level == TriageLevel.EMERGENCY:
            # Rules alone confirm an emergency — skip the LLM entirely.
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
            should_ask = (
                not rule_result.triggered
                and not summary.danger_signs
                and not summary.is_complete
                and user_turns < self.max_user_turns
            )
            if should_ask:
                question = (
                    summary.clarifying_question or _DEFAULT_CLARIFYING_QUESTION
                )
                session.append({"role": "assistant", "content": question})
                return question

        # Step 4 — Final triage: classifier → arbiter → log → alert → template.
        classifier_result = self.classifier.classify(summary)
        decision = self.arbiter.decide(rule_result, classifier_result)

        self.logger.log_triage_event(
            user_id, rule_result, classifier_result, decision, summary
        )
        self.alerts.dispatch(user_id, summary, rule_result, decision)

        reply = self.templates.get_reply(decision.final_level)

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
    """Long-poll Telegram's getUpdates endpoint and reply to each message."""
    pipeline = pipeline or MPulsePipeline()
    token = (token or os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()

    if not token:
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN is not set. Export it or pass token= explicitly."
        )

    base = f"https://api.telegram.org/bot{token}"
    offset = 0

    while True:
        try:
            updates = _telegram_get_updates(
                base, offset, _TELEGRAM_POLL_TIMEOUT_SECONDS
            )
        except Exception as exc:  # noqa: BLE001 — never crash the loop
            print(f"[telegram] getUpdates failed: {exc}")
            continue

        for update in updates:
            update_id = update.get("update_id")
            if update_id is not None:
                offset = update_id + 1

            message = update.get("message") or {}
            chat = message.get("chat") or {}
            chat_id = chat.get("id")
            text = message.get("text")

            if chat_id is None or not isinstance(text, str):
                continue

            try:
                reply = pipeline.handle_message(chat_id, text)
            except Exception as exc:  # noqa: BLE001 — keep the bot responding
                reply = (
                    "Sorry, something went wrong on our side. Please try again "
                    "in a moment."
                )
                print(f"[telegram] pipeline error for chat {chat_id}: {exc}")

            try:
                _telegram_send_message(
                    base, chat_id, reply, _TELEGRAM_SEND_TIMEOUT_SECONDS
                )
            except Exception as exc:  # noqa: BLE001 — log and keep polling
                print(f"[telegram] sendMessage failed for chat {chat_id}: {exc}")


def _telegram_get_updates(
    base_url: str, offset: int, read_timeout: float
) -> list[dict[str, Any]]:
    url = f"{base_url}/getUpdates?timeout=25&offset={offset}"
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


# ---------------------------------------------------------------------- #
# Entry point
# ---------------------------------------------------------------------- #

if __name__ == "__main__":
    if os.getenv("TELEGRAM_BOT_TOKEN", "").strip():
        run_telegram_polling()
    else:
        run_cli()