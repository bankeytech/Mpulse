"""Shared triage schema types (canonical source of truth).

Both the deterministic classifier and the sklearn stand-in (via
``src.ml_classifier.SklearnTriageClassifier``) and the ``SafetyArbiter``
consume these types. Keeping a single canonical definition here means
``isinstance`` / type-identity checks work consistently across the codebase.

⚠️ Health-safety warning: these schemas carry no clinical validation. They
describe the mechanics of a synthetic-data demo pipeline, not real patient
triage. Emergency recall is the metric that matters most; real-world
validation is required before any clinical use.
"""
from enum import IntEnum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class TriageLevel(IntEnum):
    ROUTINE = 1
    PRIORITY = 2
    EMERGENCY = 3

    def escalate(self) -> "TriageLevel":
        if self == TriageLevel.ROUTINE:
            return TriageLevel.PRIORITY
        if self == TriageLevel.PRIORITY:
            return TriageLevel.EMERGENCY
        return TriageLevel.EMERGENCY


class RuleResult(BaseModel):
    triggered: bool
    level: Optional[TriageLevel] = None
    matched_rules: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_triggered_level_consistency(self) -> "RuleResult":
        if self.triggered and self.level is None:
            raise ValueError("level must be set when triggered is True")
        if not self.triggered and self.level is not None:
            raise ValueError("level must be None when triggered is False")
        return self


# --- Stage normalization helpers -------------------------------------------
# Canonical values must match the Literal below exactly.
_CANONICAL_STAGES = {"pregnancy", "after birth", "baby", "unknown"}

# Common wordings we accept, keyed by their separator-normalized lowercase form.
_STAGE_ALIASES: dict[str, str] = {
    # pregnancy
    "pregnancy": "pregnancy",
    "pregnant": "pregnancy",
    "prenatal": "pregnancy",
    "antenatal": "pregnancy",
    "expecting": "pregnancy",
    "expecting a baby": "pregnancy",
    # after birth (incl. the underscore and hyphen drift)
    "after birth": "after birth",
    "afterbirth": "after birth",
    "after delivery": "after birth",
    "after delivering": "after birth",
    "postpartum": "after birth",
    "post partum": "after birth",
    "postnatal": "after birth",
    "post natal": "after birth",
    "post delivery": "after birth",
    "postdelivery": "after birth",
    "recently gave birth": "after birth",
    "just gave birth": "after birth",
    "gave birth": "after birth",
    "newly delivered": "after birth",
    # baby
    "baby": "baby",
    "newborn": "baby",
    "new born": "baby",
    "infant": "baby",
    "neonatal": "baby",
    "neonate": "baby",
    # unknown
    "unknown": "unknown",
    "": "unknown",
    "n/a": "unknown",
    "na": "unknown",
    "none": "unknown",
}


class CaseSummary(BaseModel):
    chief_complaint: str = Field(..., min_length=1)
    duration_hours: Optional[float] = Field(default=None, ge=0)
    gestational_weeks: Optional[int] = Field(default=None, ge=1, le=45)
    severity_reported: Optional[str] = None
    danger_signs: list[str] = Field(default_factory=list)
    is_complete: bool = False
    clarifying_question: Optional[str] = None

    # --- Prompt 4 fields (all defaulted so existing callers keep working) ---
    stage: Literal["pregnancy", "after birth", "baby", "unknown"] = "unknown"
    weeks_or_age: Optional[str] = None
    symptoms: list[str] = Field(default_factory=list)
    onset_time: Optional[str] = None
    missing_information: list[str] = Field(default_factory=list)

    @field_validator("stage", mode="before")
    @classmethod
    def normalize_stage(cls, v: object) -> str:
        """Normalize small wording drifts into one of the canonical stages.

        - ``"after_birth"`` / ``"postpartum"`` / ``"post-partum"`` -> ``"after birth"``
        - Unexpected strings (or non-strings) fall back to ``"unknown"`` rather
          than raising, so upstream templating / LLM output can't crash the app.
        """
        if v is None:
            return "unknown"
        if not isinstance(v, str):
            return "unknown"

        key = v.strip().lower()
        # Collapse underscores / hyphens and any repeated whitespace.
        key = key.replace("_", " ").replace("-", " ")
        key = " ".join(key.split())

        if not key:
            return "unknown"

        # Direct alias hit (covers "after_birth" -> "after birth", "postpartum", ...)
        if key in _STAGE_ALIASES:
            return _STAGE_ALIASES[key]

        # Already canonical (e.g. "after birth", "pregnancy", "baby", "unknown").
        if key in _CANONICAL_STAGES:
            return key

        # Anything we don't recognize degrades gracefully.
        return "unknown"


class ClassifierResult(BaseModel):
    level: TriageLevel
    confidence: float = Field(..., ge=0.0, le=1.0)


class ArbiterDecision(BaseModel):
    final_level: TriageLevel
    rule_level: Optional[TriageLevel] = None
    classifier_level: Optional[TriageLevel] = None
    # Defense-in-depth: upstream ClassifierResult already constrains confidence
    # to [0, 1]; mirroring the bound here means a hand-constructed
    # ArbiterDecision can't smuggle an out-of-range value into logs/audits.
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    escalated_due_to_uncertainty: bool = False
    reason: str