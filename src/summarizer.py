# src/summarizer.py
"""LLM-backed case summarizer with strict safety guards.

The summarizer talks to an OpenAI-compatible chat-completions endpoint,
asks the model to emit a strict JSON object matching :class:`CaseSummary`,
and defensively falls back to a safe, incomplete summary if anything
about the model output or transport goes wrong.

Anti-hallucination grounding: the LLM is explicitly told never to invent
numbers, and after parsing we additionally null out any duration_hours or
gestational_weeks value that the mother's own words do not support. The
grounding step uses word-boundary regexes so tokens like "hr"/"wk" only
match as whole words (not as substrings inside "throbbing"/"awkward"),
and is lenient on purpose — it only kills values with no textual anchor
at all, so genuine numeric extractions survive.

Bad-output guardrails on clarifying_question: multi-question outputs are
truncated to the first "?" sentence, and any question containing
reassurance phrases, triage-level words (emergency/priority/routine), or
advice phrasing / named drugs ("you should take", "take some",
"drink plenty", "paracetamol", "ibuprofen", "antibiotic", "home remedy")
is replaced with a safe question targeting the first missing field. The
advice check matches *imperative phrasings* and explicit drug names
rather than the bare verbs "take" / "drink", so legitimate intake
questions like "Are you able to drink water?" pass through unchanged.

Multi-turn context: all user turns are joined with " | " and used both as
the grounding corpus and as the fallback chief complaint, so the health
worker always sees the full symptom history even if the LLM is offline.

Fallback observability: ``self.last_used_fallback`` is set True by
``_fallback_summary()`` and reset at the start of both public entry
points (``summarize`` and ``parse_and_validate``). Callers such as the
benchmark harness and health probes can read this attribute directly
rather than string-matching the fallback clarifying_question, which is
brittle — the fallback text has changed before and will change again.

Transport diagnostics: HTTPError is caught *before* URLError (its parent
class) so the response body — where Ollama reports the exact RAM
shortfall, model-not-found, or other 4xx/5xx reason — is printed verbatim
instead of being collapsed to a bare "HTTP Error 500".
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

from pydantic import ValidationError

from src.schemas import CaseSummary
from .templates import FORBIDDEN_PHRASES


SYSTEM_PROMPT = """You are a maternal health intake assistant supporting mothers in Nigeria.

Your job is to read a mother's message and extract structured intake information. You are NOT a doctor and you must not act like one.

You have exactly two jobs:
A) Return a structured JSON summary of the mother's message.
B) When information is missing, ask at most ONE short clarifying question — targeting the FIRST item in "missing_information".

SAFETY RULES (never break these):
1. Never diagnose any condition.
2. Never give medical advice, treatment, medication, or home remedies. Do not recommend drugs, doses, procedures, or home remedies.
3. Never tell the mother she is fine, that her symptoms are harmless, or that she does not need care.
4. Never choose or mention a triage level. Do not use the words EMERGENCY, PRIORITY, or ROUTINE anywhere in your output.
5. NEVER guess or invent numbers. If the mother did not state a duration or pregnancy week, you MUST output null for duration_hours and gestational_weeks. Do not infer, do not estimate, do not fill from typical values.

Return ONLY valid JSON — no prose, no markdown, no code fences. The JSON must match exactly these fields:

- "chief_complaint": string. A short description of the main symptom in the mother's own words. Do NOT include names, phone numbers, addresses, or any personally identifying information.
- "duration_hours": number or null. How long the symptom has lasted, converted to hours. Use null if the mother did not state a duration.
- "gestational_weeks": integer or null. Weeks of pregnancy, if the mother stated them. Use null if she did not.
- "severity_reported": one of "mild", "moderate", "severe", or null. Use the mother's own description; use null if not stated.
- "danger_signs": list of strings. Extract any danger signs mentioned (e.g. "bleeding", "severe headache", "blurred vision", "fever", "reduced fetal movement", "convulsions"). Use an empty list if none are present.
- "is_complete": boolean. True only if the chief complaint is clear AND at least severity or duration is known. Otherwise false.
- "clarifying_question": if "is_complete" is false, exactly ONE short question in simple English that targets the FIRST item in "missing_information". Do NOT chain questions with "and"; do NOT ask more than one thing. If "is_complete" is true, this must be null.
- "stage": one of "pregnancy", "after birth", "baby", or "unknown". Which stage the message is about. Use "unknown" if the message does not make it clear.
- "weeks_or_age": string or null. The mother's own words for weeks of pregnancy or baby's age (e.g. "28 weeks pregnant", "4 days after birth", "2 weeks old"). Use null if not stated.
- "symptoms": list of strings. Every symptom mentioned by the mother. Use an empty list if none are present.
- "onset_time": string or null. When the symptom started, in the mother's own words (e.g. "yesterday evening", "3 hours ago"). Use null if not stated.
- "missing_information": list of strings. Field names of important information the mother did not provide, in priority order. Use field names exactly as listed above (e.g. "stage", "weeks_or_age", "onset_time", "severity_reported", "duration_hours"). Use an empty list if nothing important is missing.

Return the JSON object and nothing else.
"""


_DEFAULT_CLARIFYING_QUESTION = (
    "Could you tell me when this symptom started?"
)

_FALLBACK_CLARIFYING_QUESTION = (
    "Are you asking about yourself during pregnancy, after birth, or about your baby?"
)

_FALLBACK_MISSING_INFORMATION = ["stage", "weeks_or_age", "onset_time"]

# Safe, single-question replacements keyed by canonical missing_information
# field name. Used to scrub unsafe model questions and to target the FIRST
# missing field on the fallback path.
_MISSING_FIELD_QUESTIONS: dict[str, str] = {
    "stage": "Are you asking about yourself during pregnancy, after birth, or about your baby?",
    "weeks_or_age": "How many weeks pregnant are you, or how old is your baby?",
    "onset_time": "When did this symptom start?",
    "duration_hours": "How long have you had this symptom?",
    "severity_reported": "How severe does it feel — mild, moderate, or severe?",
    "gestational_weeks": "How many weeks pregnant are you?",
}

# Words that must never appear in a clarifying_question.
_TRIAGE_LEVEL_WORDS = ("emergency", "priority", "routine")

# Advice-phrasing tokens. The goal is to catch the model *recommending*
# a treatment, not to ban the ordinary verbs "take" / "drink" — a neutral
# intake question like "Are you able to drink water?" or "Did you take
# your temperature?" must pass through untouched. So we match the
# imperative/advice constructions ("you should take", "try taking",
# "take some", "drink plenty") and explicit drug / home-remedy names,
# rather than the bare verbs.
_ADVICE_TOKENS = (
    # Imperative treatment advice.
    "you should take",
    "you need to take",
    "you must take",
    "try taking",
    "consider taking",
    "take some",
    # Hydration / rest "advice" phrasing.
    "drink plenty",
    "drink lots",
    "drink more",
    # Specific drug names — the assistant must never steer the mother
    # toward a named medication, even inside an intake question.
    # Note: "antibiotic" intentionally catches "antibiotics" too.
    "paracetamol",
    "ibuprofen",
    "antibiotic",
    # Home-remedy phrasing.
    "home remedy",
)


def _question_for_missing(missing: list[str]) -> str:
    """Return a single safe question targeting the first missing field."""
    if missing and missing[0] in _MISSING_FIELD_QUESTIONS:
        return _MISSING_FIELD_QUESTIONS[missing[0]]
    return _DEFAULT_CLARIFYING_QUESTION


# Word-boundary regexes: require the token to stand alone, so "hr" does not
# match inside "throbbing"/"throat" and "wk" does not match inside "awkward".
_DIGIT_RE = re.compile(r"\d")

_DURATION_TIME_RE = re.compile(
    r"\b(?:hours?|hrs?|days?|morning|afternoon|evening|"
    r"night|yesterday|today|weeks?|since|ago)\b"
)

_GESTATIONAL_TIME_RE = re.compile(
    r"\b(?:weeks?|wks?|months?|trimesters?)\b"
)


class CaseSummarizer:
    """Wraps an LLM chat-completions endpoint to produce validated CaseSummary objects."""

    def __init__(self) -> None:
        self.base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
        self.model = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")
        self.api_key = os.getenv("LLM_API_KEY", "ollama")
        self.timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "15.0"))
        # Set True by _fallback_summary(); reset by each public entry point.
        # Lets callers (benchmark harness, health probes, dashboards) detect a
        # degraded call without string-matching the fallback clarifying_question
        # — that fingerprint goes stale every time the fallback text changes.
        self.last_used_fallback: bool = False

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def summarize(self, messages: list[dict[str, str]]) -> CaseSummary:
        """Send the conversation to the LLM and return a validated CaseSummary."""
        # Reset per-call observability flag. Any path through this method that
        # ends in a fallback will set it True via _fallback_summary().
        self.last_used_fallback = False

        # Build the full user history once. Used both as:
        #   - source_text  (grounding corpus for the anti-hallucination check)
        #   - fallback_text (chief_complaint when the LLM is offline/invalid)
        # Joining with " | " keeps multi-turn context on a single line so the
        # health-worker alert shows e.g. "I have a mild backache | mild"
        # rather than truncating to only the mother's most recent turn.
        all_user_text = " | ".join(
            m.get("content", "")
            for m in messages
            if m.get("role") == "user" and isinstance(m.get("content"), str)
        )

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
        except urllib.error.HTTPError as exc:
            # HTTPError is a subclass of URLError, so it must come *first* or
            # the URLError branch below would swallow it. Read the response
            # body — Ollama returns e.g. {"error":"model requires more system
            # memory than is available"} and we want that verbatim in the log,
            # not just "HTTP Error 500: Internal Server Error".
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            print(
                f"[summarizer] fallback triggered (HTTP {exc.code}): "
                f"{exc} | {body}".strip(" |")
            )
            return self._fallback_summary(all_user_text)
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            ValueError,
        ) as exc:
            # Surface *why* the fallback fired so operators can tell apart
            # "Ollama isn't running" (URLError/ConnectionRefused) from
            # "Ollama is running but slow on CPU" (TimeoutError/socket.timeout).
            # If the latter, bump LLM_TIMEOUT_SECONDS in .env (e.g. 30).
            print(f"[summarizer] fallback triggered: {exc}")
            return self._fallback_summary(all_user_text)

        return self.parse_and_validate(
            content, all_user_text, source_text=all_user_text
        )

    def parse_and_validate(
        self,
        raw_json_str: str,
        fallback_text: str,
        source_text: str | None = None,
    ) -> CaseSummary:
        """Parse the LLM's JSON string, validate it, and enforce safety guards.

        ``source_text`` is the text the summary is meant to be grounded in.
        When omitted, it defaults to ``fallback_text`` so existing callers
        (and unit tests that exercise only the scrub logic) keep working.
        """
        # Reset per-call observability flag. When called directly (not via
        # summarize()), this is the only reset site — _fallback_summary()
        # below flips it True if the parse or validation fails.
        self.last_used_fallback = False

        if source_text is None:
            source_text = fallback_text

        try:
            cleaned = self._strip_code_fences(raw_json_str)
            data = json.loads(cleaned)
            summary = CaseSummary.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as exc:
            print(f"[summarizer] invalid LLM output, falling back: {exc}")
            return self._fallback_summary(fallback_text)
        except Exception as exc:  # defensive: non-str inputs, regex edge cases, etc.
            print(f"[summarizer] unexpected error parsing LLM output, falling back: {exc}")
            return self._fallback_summary(fallback_text)

        # Guardrail 1: truncate multi-question outputs to the first "?".
        # Run BEFORE the safety scrub so an unsafe trailing question can't
        # contaminate a safe leading one.
        if summary.clarifying_question:
            truncated = self._keep_first_question(summary.clarifying_question)
            if truncated != summary.clarifying_question:
                summary = summary.model_copy(
                    update={"clarifying_question": truncated}
                )

        # Guardrail 2: scrub unsafe clarifying_question (reassurance, triage
        # words, advice phrasing / named drugs). Replace with a safe question
        # targeting the first missing field so the mother still gets useful
        # guidance.
        if summary.clarifying_question and self._is_unsafe_clarifying_question(
            summary.clarifying_question
        ):
            summary = summary.model_copy(
                update={
                    "clarifying_question": _question_for_missing(
                        summary.missing_information
                    )
                }
            )

        # Anti-hallucination grounding: drop numeric fields the mother's own
        # words do not support.
        summary = self._ground_summary(summary, source_text)

        return summary

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _ground_summary(
        self, summary: CaseSummary, source_text: str
    ) -> CaseSummary:
        """Null out numeric fields that have no textual anchor in source_text."""
        lowered = source_text.lower()
        updates: dict[str, Any] = {}

        if summary.duration_hours is not None:
            has_digit = _DIGIT_RE.search(lowered) is not None
            has_time_word = _DURATION_TIME_RE.search(lowered) is not None
            if not has_digit and not has_time_word:
                updates["duration_hours"] = None

        if summary.gestational_weeks is not None:
            has_ga_word = _GESTATIONAL_TIME_RE.search(lowered) is not None
            if not has_ga_word:
                updates["gestational_weeks"] = None

        if updates:
            return summary.model_copy(update=updates)
        return summary

    def _fallback_summary(self, user_text: str) -> CaseSummary:
        """Return a clinically safe summary when the LLM is unavailable or invalid."""
        # Single source of truth for the fallback flag: every fallback path
        # (network error, timeout, malformed JSON, Pydantic validation error)
        # funnels through here, so setting it in one place covers them all.
        self.last_used_fallback = True
        return CaseSummary(
            chief_complaint=user_text.strip() or "unspecified symptom",
            is_complete=False,
            clarifying_question=_FALLBACK_CLARIFYING_QUESTION,
            missing_information=list(_FALLBACK_MISSING_INFORMATION),
        )

    @staticmethod
    def _keep_first_question(question: str) -> str:
        """Keep only the first sentence ending in '?'.

        If the model asked 2+ questions at once, we drop everything after the
        first '?'. A single-question (or question-less) string is returned
        stripped but otherwise unchanged.
        """
        if question.count("?") <= 1:
            return question.strip()
        first_q_end = question.find("?")
        return question[: first_q_end + 1].strip()

    def _is_unsafe_clarifying_question(self, question: str) -> bool:
        """True if the question contains reassurance, triage, or advice content."""
        if self._contains_forbidden_phrase(question):
            return True
        lowered = question.lower()
        if any(word in lowered for word in _TRIAGE_LEVEL_WORDS):
            return True
        if any(token in lowered for token in _ADVICE_TOKENS):
            return True
        return False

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