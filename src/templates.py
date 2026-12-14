from pathlib import Path

import yaml

from src.schemas import TriageLevel


FORBIDDEN_PHRASES = (
    "you are fine",
    "nothing to worry about",
    "you have ",
)

# Named (non-triage) templates that must be present.
REQUIRED_NAMED_KEYS = ("UNCLEAR", "CHECK_IN")

# Key inside CLARIFYING_QUESTIONS used as the fallback.
CLARIFYING_DEFAULT_KEY = "default"

# Defaults so that missing placeholders never raise KeyError.
DEFAULT_PLACEHOLDERS = {
    "case_id": "pending",
    "stage_label": "your symptoms",
}


class _SafeFormatDict(dict):
    """dict subclass that returns '' for unknown keys during format_map."""

    def __missing__(self, key: str) -> str:  # noqa: D105
        return ""


class TemplateManager:
    def __init__(self, yaml_path: str | Path = "config/templates.yaml"):
        self.yaml_path = Path(yaml_path)
        self._templates: dict[TriageLevel, str] = {}
        self._named: dict[str, str] = {}
        self._clarifying: dict[str, str] = {}
        self._load_templates()

    # ── Loading & validation ────────────────────────────────────────────
    def _load_templates(self) -> None:
        with open(self.yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if not isinstance(data, dict):
            raise ValueError(
                f"Invalid templates YAML: expected a mapping, got {type(data)}"
            )

        # Normalize top-level keys to uppercase; keep raw values so nested
        # mappings (CLARIFYING_QUESTIONS) survive.
        normalized: dict[str, object] = {}
        for k, v in data.items():
            key = str(k).strip().upper()
            if v is not None:
                normalized[key] = v

        # 1) Triage levels: non-empty str.
        missing: list[str] = []
        empty: list[str] = []
        for level in TriageLevel:
            key = level.name
            if key not in normalized:
                missing.append(key)
                continue
            value = normalized[key]
            if not isinstance(value, str) or not value.strip():
                empty.append(key)

        if missing or empty:
            problems = []
            if missing:
                problems.append(f"missing levels: {missing}")
            if empty:
                problems.append(f"empty messages for: {empty}")
            raise ValueError(
                "Template validation failed — " + "; ".join(problems)
            )

        self._templates = {
            level: str(normalized[level.name]).strip()
            for level in TriageLevel
        }

        # 2) Named notices (UNCLEAR, CHECK_IN): non-empty str.
        named_missing: list[str] = []
        named_empty: list[str] = []
        for key in REQUIRED_NAMED_KEYS:
            if key not in normalized:
                named_missing.append(key)
                continue
            value = normalized[key]
            if not isinstance(value, str) or not value.strip():
                named_empty.append(key)

        if named_missing or named_empty:
            problems = []
            if named_missing:
                problems.append(f"missing named templates: {named_missing}")
            if named_empty:
                problems.append(f"empty named templates: {named_empty}")
            raise ValueError(
                "Template validation failed — " + "; ".join(problems)
            )

        self._named = {
            key: str(normalized[key]).strip() for key in REQUIRED_NAMED_KEYS
        }

        # 3) CLARIFYING_QUESTIONS: dict with at least "default",
        #    all values non-empty str.
        clarifying_raw = normalized.get("CLARIFYING_QUESTIONS")
        if not isinstance(clarifying_raw, dict):
            raise ValueError(
                "Template validation failed — CLARIFYING_QUESTIONS must be a mapping"
            )

        clarifying: dict[str, str] = {}
        bad_clarifying: list[str] = []
        for k, v in clarifying_raw.items():
            ckey = str(k).strip().lower()
            if not isinstance(v, str) or not v.strip():
                bad_clarifying.append(ckey)
                continue
            clarifying[ckey] = v.strip()

        if bad_clarifying:
            raise ValueError(
                "Template validation failed — empty/non-string clarifying "
                f"questions for: {bad_clarifying}"
            )

        if CLARIFYING_DEFAULT_KEY not in clarifying:
            raise ValueError(
                "Template validation failed — CLARIFYING_QUESTIONS must "
                f"contain '{CLARIFYING_DEFAULT_KEY}'"
            )

        self._clarifying = clarifying

        # 4) Safety guardrail: reject forbidden phrases in EVERY string.
        for level, msg in self._templates.items():
            self._assert_safe(msg, f"triage level {level.name}")
        for key, msg in self._named.items():
            self._assert_safe(msg, f"named template {key}")
        for key, msg in self._clarifying.items():
            self._assert_safe(msg, f"clarifying question '{key}'")

    @staticmethod
    def _assert_safe(text: str, label: str) -> None:
        lower = text.lower()
        for phrase in FORBIDDEN_PHRASES:
            if phrase in lower:
                raise ValueError(
                    f"Forbidden phrase '{phrase}' found in {label}"
                )

    # ── Rendering ───────────────────────────────────────────────────────
    def _render(self, template: str, placeholders: dict[str, object]) -> str:
        values: dict[str, object] = dict(DEFAULT_PLACEHOLDERS)
        # Explicit None should still fall back to the default placeholder.
        values.update(
            {k: v for k, v in placeholders.items() if v is not None}
        )
        try:
            return template.format_map(_SafeFormatDict(values))
        except (ValueError, IndexError, KeyError, AttributeError):
            # Malformed format spec in a template should never crash a reply.
            return template

    def render_triage(self, level: TriageLevel, **placeholders: object) -> str:
        """Render a triage reply with safe placeholder defaults."""
        if level not in self._templates:
            raise KeyError(f"Unknown triage level: {level!r}")
        return self._render(self._templates[level], placeholders)

    # Backward-compatible entry point used by existing callers.
    def get_reply(self, level: TriageLevel) -> str:
        return self.render_triage(level)

    def get_clarifying_question(
        self, missing_information: list[str] | None = None
    ) -> str:
        """Pick an approved clarifying question for the first recognized field.

        Never returns free-form model text; always falls back to the
        approved 'default' question.
        """
        if missing_information:
            for field in missing_information:
                if not isinstance(field, str):
                    continue
                key = field.strip().lower()
                if key == CLARIFYING_DEFAULT_KEY:
                    continue
                if key in self._clarifying:
                    return self._clarifying[key]
        return self._clarifying[CLARIFYING_DEFAULT_KEY]

    def get_named(self, key: str, **placeholders: object) -> str:
        """Render a named template such as 'UNCLEAR' or 'CHECK_IN'."""
        name = str(key).strip().upper()
        if name not in self._named:
            raise KeyError(
                f"No named template '{key}'. Available: {sorted(self._named)}"
            )
        return self._render(self._named[name], placeholders)