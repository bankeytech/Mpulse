from enum import IntEnum
from typing import Optional

from pydantic import BaseModel, Field, model_validator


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


class CaseSummary(BaseModel):
    chief_complaint: str = Field(..., min_length=1)
    duration_hours: Optional[float] = Field(default=None, ge=0)
    gestational_weeks: Optional[int] = Field(default=None, ge=1, le=45)
    severity_reported: Optional[str] = None
    danger_signs: list[str] = Field(default_factory=list)
    is_complete: bool = False
    clarifying_question: Optional[str] = None


class ClassifierResult(BaseModel):
    level: TriageLevel
    confidence: float = Field(..., ge=0.0, le=1.0)


class ArbiterDecision(BaseModel):
    final_level: TriageLevel
    rule_level: Optional[TriageLevel] = None
    classifier_level: Optional[TriageLevel] = None
    confidence: Optional[float] = None
    escalated_due_to_uncertainty: bool = False
    reason: str