from pathlib import Path

import yaml

from src.schemas import TriageLevel


FORBIDDEN_PHRASES = (
    "you are fine",
    "nothing to worry about",
    "you have ",
)


class TemplateManager:
    def __init__(self, yaml_path: str | Path = "config/templates.yaml"):
        self.yaml_path = Path(yaml_path)
        self._templates: dict[TriageLevel, str] = {}
        self._load_templates()

    def _load_templates(self) -> None:
        with open(self.yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if not isinstance(data, dict):
            raise ValueError(
                f"Invalid templates YAML: expected a mapping, got {type(data)}"
            )

        # Normalize keys to uppercase for matching against TriageLevel names
        normalized = {
            str(k).strip().upper(): str(v).strip()
            for k, v in data.items()
            if v is not None
        }

        # Fail-fast: every TriageLevel must have a non-empty message
        missing = []
        empty = []
        for level in TriageLevel:
            key = level.name
            if key not in normalized:
                missing.append(key)
            elif not normalized[key]:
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

        # Safety guardrail: reject forbidden reassuring phrases
        for level in TriageLevel:
            msg = normalized[level.name]
            lower_msg = msg.lower()
            for phrase in FORBIDDEN_PHRASES:
                if phrase in lower_msg:
                    raise ValueError(
                        f"Forbidden phrase '{phrase}' found in template for {level.name}"
                    )

        self._templates = {
            level: normalized[level.name] for level in TriageLevel
        }

    def get_reply(self, level: TriageLevel) -> str:
        return self._templates[level]