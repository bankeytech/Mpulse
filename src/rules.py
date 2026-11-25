from pathlib import Path
from typing import Optional

import yaml

from src.schemas import RuleResult, TriageLevel


class RuleEngine:
    def __init__(self, yaml_path: str | Path = "config/red_flags.yaml"):
        self.yaml_path = Path(yaml_path)
        self._rules: dict = {}
        self._load_rules()

    def _load_rules(self) -> None:
        with open(self.yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if not isinstance(data, dict):
            raise ValueError(f"Invalid red-flags YAML: expected a mapping, got {type(data)}")

        self._rules = {
            "emergency": data.get("emergency") or {},
            "priority": data.get("priority") or {},
        }

    def evaluate(
        self,
        text: str,
        danger_signs: list[str] | None = None,
    ) -> RuleResult:
        # Normalize inputs to lowercase
        haystack_parts = [text.lower()]
        if danger_signs:
            haystack_parts.extend(ds.lower() for ds in danger_signs)
        haystack = " ".join(haystack_parts)

        matched_rules: list[str] = []
        highest_level: Optional[TriageLevel] = None

        # Check emergency rules first (highest severity)
        for rule_name, phrases in self._rules.get("emergency", {}).items():
            if not phrases:
                continue
            for phrase in phrases:
                if phrase.lower() in haystack:
                    if rule_name not in matched_rules:
                        matched_rules.append(rule_name)
                    highest_level = TriageLevel.EMERGENCY
                    break  # no need to check more phrases for this rule

        # Check priority rules
        for rule_name, phrases in self._rules.get("priority", {}).items():
            if not phrases:
                continue
            for phrase in phrases:
                if phrase.lower() in haystack:
                    if rule_name not in matched_rules:
                        matched_rules.append(rule_name)
                    if highest_level is None:
                        highest_level = TriageLevel.PRIORITY
                    break

        triggered = highest_level is not None
        return RuleResult(
            triggered=triggered,
            level=highest_level,
            matched_rules=matched_rules,
        )
        