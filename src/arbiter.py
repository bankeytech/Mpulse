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
                f"confidence_threshold must be in (0.0, 1.0], got {confidence_threshold}"
            )
        self.confidence_threshold = confidence_threshold

    def decide(
        self,
        rule_result: RuleResult,
        classifier_result: Optional[ClassifierResult] = None,
    ) -> ArbiterDecision:
        escalated_due_to_uncertainty = False

        # Step A: Classifier evaluation & uncertainty check
        if classifier_result is None:
            effective_classifier_level = TriageLevel.PRIORITY
            escalated_due_to_uncertainty = True
            classifier_level_for_audit = None
            confidence_for_audit = None
            classifier_note = "classifier unavailable (fail-safe to PRIORITY)"
        else:
            effective_classifier_level = classifier_result.level
            classifier_level_for_audit = classifier_result.level
            confidence_for_audit = classifier_result.confidence

            if classifier_result.confidence < self.confidence_threshold:
                effective_classifier_level = effective_classifier_level.escalate()
                escalated_due_to_uncertainty = True
                classifier_note = (
                    f"classifier level {classifier_result.level.name} "
                    f"(confidence {classifier_result.confidence:.2f} < {self.confidence_threshold}) "
                    f"escalated to {effective_classifier_level.name}"
                )
            else:
                classifier_note = (
                    f"classifier level {classifier_result.level.name} "
                    f"(confidence {classifier_result.confidence:.2f} >= {self.confidence_threshold})"
                )

        # Step B: Never downgrade a rule hit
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

        # Step C: Audit reason
        reason = f"{rule_note}. {classifier_note}."

        return ArbiterDecision(
            final_level=final_level,
            rule_level=rule_result.level if rule_result.triggered else None,
            classifier_level=classifier_level_for_audit,
            confidence=confidence_for_audit,
            escalated_due_to_uncertainty=escalated_due_to_uncertainty,
            reason=reason,
        )