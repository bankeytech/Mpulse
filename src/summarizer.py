
"""LLM-backed case summarizer with strict safety guards.

The summarizer talks to an OpenAI-compatible chat-completions endpoint,
asks the model to emit a strict JSON object matching :class:`CaseSummary`,
and defensively falls back to a safe, incomplete summary if anything
about the model output or transport goes wrong.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

from src.schemas import CaseSummary
from .templates import FORBIDDEN_PHRASES


SYSTEM_PROMPT = """You are a maternal health intake assistant supporting mothers in Nigeria.

Your job is to read a mother's message and extract structured intake information. You are NOT a doctor and you must not act like one.

SAFETY RULES (never break these):
1. Never diagnose any condition.
2. Never give medical treatment advice (no drugs, doses, home remedies, or procedures).
3. Never tell the mother she is fine, that her symptoms are harmless, or that she does not need care.

Return ONLY valid JSON — no prose, no markdown, no code fences. The JSON must match exactly these fields:

- "chief_complaint": string. A short description of the main symptom in the mother's own words. Do NOT include names, phone numbers, addresses, or any personally identifying information.
- "duration_hours": number or null. How long the symptom has lasted, converted to hours. Use null if unknown.
- "gestational_weeks": integer or null. Weeks of pregnancy, if stated. Use null if unknown.
- "severity_reported": one of "mild", "moderate", "severe", or null. Use the mother's own description; use null if not stated.
- "danger_signs": list of strings. Extract any danger signs mentioned (e.g. "bleeding", "severe headache", "blurred vision", "fever", "reduced fetal movement", "convulsions"). Use an empty list if none are present.
- "is_complete": boolean. True only if the chief complaint is clear AND at least severity or duration is known. Otherwise false.
- "clarifying_question": if "is_complete" is false, a single short question in simple English asking for the most important missing information. If "is_complete" is true, this must be null.

Return the JSON object and nothing else.
"""


_DEFAULT_CLARIFYING_QUESTION = (
    "Could you share how long you have had this symptom and how many weeks "
    "pregnant you are?"
)

_FALLBACK_CLARIFYING_QUESTION = (
    "Could you tell me how long you have felt this way and how severe it "
    "feels (mild, moderate, or severe)?"
)


class CaseSummarizer:
    """Wraps an LLM chat-completions endpoint to produce validated CaseSummary objects."""

    def __init__(self) -> None:
        self.base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
        self.model = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")
        self.api_key = os.getenv("LLM_API_KEY", "ollama")
        self.timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "15.0"))

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def summarize(self, messages: list[dict[str, str]]) -> CaseSummary:
        """Send the conversation to the LLM and return a validated CaseSummary."""
        fallback_text = self._latest_user_text(messages)

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                *messages,
            ],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }

        try:
            response_body = self._post_chat_completions(payload)
            content = self._extract_content(response_body)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
            return self._fallback_summary(fallback_text)

        return self.parse_and_validate(content, fallback_text)

    def parse_and_validate(
        self, raw_json_str: str, fallback_text: str
    ) -> CaseSummary:
        """Parse the LLM's JSON string, validate it, and enforce safety guards."""
        try:
            cleaned = self._strip_code_fences(raw_json_str)
            data = json.loads(cleaned)
            summary = CaseSummary.model_validate(data)
        except Exception:
            return self._fallback_summary(fallback_text)

        # Safety check on clarifying_question.
        if summary.clarifying_question and self._contains_forbidden_phrase(
            summary.clarifying_question
        ):
            summary = summary.model_copy(
                update={"clarifying_question": _DEFAULT_CLARIFYING_QUESTION}
            )

        return summary

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _fallback_summary(self, user_text: str) -> CaseSummary:
        """Return a clinically safe summary when the LLM is unavailable or invalid."""
        return CaseSummary(
            chief_complaint=user_text.strip() or "unspecified symptom",
            is_complete=False,
            clarifying_question=_FALLBACK_CLARIFYING_QUESTION,
        )

    def _post_chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )

        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            raw = response.read().decode("utf-8")

        return json.loads(raw)

    @staticmethod
    def _extract_content(response_body: dict[str, Any]) -> str:
        choices = response_body.get("choices") or []
        if not choices:
            raise ValueError("LLM response contained no choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("LLM response contained empty content")
        return content

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        return cleaned.strip()

    @staticmethod
    def _contains_forbidden_phrase(text: str) -> bool:
        lowered = text.lower()
        return any(phrase.lower() in lowered for phrase in FORBIDDEN_PHRASES)

    @staticmethod
    def _latest_user_text(messages: list[dict[str, str]]) -> str:
        for message in reversed(messages):
            if message.get("role") == "user":
                content = message.get("content", "")
                if isinstance(content, str):
                    return content
        return ""