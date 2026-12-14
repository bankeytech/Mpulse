"""Safety Arbiter — combines rule-engine output with classifier output.

This is the load-bearing safety layer in front of the ML stand-in. Its
contract is pinned by ``tests/test_arbiter.py``:

  Rule 1  Classifier higher than rule  → classifier level wins.
  Rule 2  Rule hit is never downgraded  → rule level is a floor.
  Rule 3  Low-confidence ROUTINE        → escalate to PRIORITY.
  Rule 4  Low-confidence PRIORITY       → escalate to EMERGENCY.
  Rule 5  Low-confidence EMERGENCY      → capped at EMERGENCY.
  Rule 6  Unclear message               → escalate one step even at high confidence.
  Rule 7  Low confidence + unclear      → escalate EXACTLY ONCE (not stacked).
  Rule 8  Missing classifier            → fail safe:
                                          * no rule  → PRIORITY
                                          * with rule → rule level (never lowered)

⚠️ Health-safety warning: the arbiter reduces risk but does NOT make this
system clinically safe. The stand-in classifier is synthetic-data-only;
the arbiter cannot compensate for that. Emergency recall remains the metric
that matters most, and real-world validation is required before any clinical use.
"""
from typing import Optional

from src.schemas import (
    ArbiterDecision,
    ClassifierResult,
    RuleResult,
    TriageLevel,
)


class SafetyArbiter:
    def __init__(self, confidence_threshold: float = 0.75):
        if not (0.0 < confidence_threshold <= 1.0):
            raise ValueError(
                f"confidence_threshold must be in (0.0, 1.0], got "
                f"{confidence_threshold}"
            )
        self.confidence_threshold = confidence_threshold

    def decide(
        self,
        rule_result: RuleResult,
        classifier_result: Optional[ClassifierResult] = None,
        is_unclear: bool = False,                       # ← GREEN STEP: new arg
    ) -> ArbiterDecision:
        escalated_due_to_uncertainty = False

        # ---- Step A: Classifier evaluation & uncertainty check ----------
        if classifier_result is None:
            # Missing classifier → fail-safe to PRIORITY. Never stack on top
            # of this (Rule 7 & 8): is_unclear is noted in the reason but
            # does NOT cause a second escalation.
            effective_classifier_level = TriageLevel.PRIORITY
            escalated_due_to_uncertainty = True
            classifier_level_for_audit = None
            confidence_for_audit = None
            classifier_note = "classifier unavailable (fail-safe to PRIORITY)"
            if is_unclear:
                classifier_note += "; message also flagged as unclear"
        else:
            effective_classifier_level = classifier_result.level
            classifier_level_for_audit = classifier_result.level
            confidence_for_audit = classifier_result.confidence

            # ← GREEN STEP: single predicate drives escalation.
            low_confidence = (
                classifier_result.confidence < self.confidence_threshold
            )

            # Collect the exact trigger(s) for the audit reason.
            triggers: list[str] = []
            if low_confidence:
                triggers.append(
                    f"low confidence "
                    f"({classifier_result.confidence:.2f} < "
                    f"{self.confidence_threshold})"
                )
            if is_unclear:
                triggers.append("unclear message")

            if low_confidence or is_unclear:
                # Escalate EXACTLY ONCE, even when both triggers fire (Rule 7).
                effective_classifier_level = (
                    effective_classifier_level.escalate()
                )
                escalated_due_to_uncertainty = True
                classifier_note = (
                    f"classifier level {classifier_result.level.name} "
                    f"({'; '.join(triggers)}); escalated once to "
                    f"{effective_classifier_level.name}"
                )
            else:
                classifier_note = (
                    f"classifier level {classifier_result.level.name} "
                    f"(confidence {classifier_result.confidence:.2f} >= "
                    f"{self.confidence_threshold}); no escalation"
                )

        # ---- Step B: Never downgrade a rule hit -------------------------
        if rule_result.triggered and rule_result.level is not None:
            final_level = max(rule_result.level, effective_classifier_level)
            rule_note = (
                f"rule hit at {rule_result.level.name} "
                f"(matched: {', '.join(rule_result.matched_rules) or 'none'}); "
                f"final = max(rule, classifier) = {final_level.name}"
            )
        else:
            final_level = effective_classifier_level
            rule_note = "no rule triggered; using classifier level"

        # ---- Step C: Audit reason ---------------------------------------
        reason = f"{rule_note}. {classifier_note}."

        return ArbiterDecision(
            final_level=final_level,
            rule_level=rule_result.level if rule_result.triggered else None,
            classifier_level=classifier_level_for_audit,
            confidence=confidence_for_audit,
            escalated_due_to_uncertainty=escalated_due_to_uncertainty,
            reason=reason,
        )