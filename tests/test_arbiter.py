"""Unit tests for src.arbiter.SafetyArbiter.

Written first (TDD) so the arbiter contract is pinned before implementation.
Every one of the 8 arbiter rules has its own explicit test. Rule 8 has two
branches (no-rule and with-rule), each with its own expected outcome.

Run:  pytest tests/test_arbiter.py -v
"""
from __future__ import annotations

import pytest

from src.arbiter import SafetyArbiter
from src.schemas import (
    ClassifierResult,
    RuleResult,
    TriageLevel,
)


# ---- Fixtures / helpers --------------------------------------------------

@pytest.fixture
def arbiter() -> SafetyArbiter:
    """Default arbiter — confidence_threshold = 0.75.

    Every 'low' test sample is ≤ 0.60; every 'high' sample is ≥ 0.90.
    This keeps the tests independent of the exact threshold value.
    """
    return SafetyArbiter()


def _cr(level: TriageLevel, confidence: float) -> ClassifierResult:
    """Shorthand to build a ClassifierResult."""
    return ClassifierResult(level=level, confidence=confidence)


def _no_rule() -> RuleResult:
    """No rule engine hit."""
    return RuleResult(triggered=False, level=None, matched_rules=[])


def _rule(level: TriageLevel, matched=("test_rule",)) -> RuleResult:
    """Rule engine hit at a given level."""
    return RuleResult(triggered=True, level=level, matched_rules=list(matched))


# ---- Rule 1: classifier higher than rule wins ---------------------------

def test_rule1_classifier_higher_than_rule(arbiter):
    """Rule = PRIORITY, classifier = EMERGENCY (0.90) → EMERGENCY."""
    decision = arbiter.decide(
        rule_result=_rule(TriageLevel.PRIORITY),
        classifier_result=_cr(TriageLevel.EMERGENCY, 0.90),
    )
    assert decision.final_level == TriageLevel.EMERGENCY
    # High-confidence classifier, no uncertainty signal → not escalated.
    assert decision.escalated_due_to_uncertainty is False


# ---- Rule 2: rule hit is never downgraded ------------------------------

def test_rule2_never_downgrade_rule(arbiter):
    """Rule = EMERGENCY, classifier = ROUTINE (0.99) → EMERGENCY."""
    decision = arbiter.decide(
        rule_result=_rule(TriageLevel.EMERGENCY),
        classifier_result=_cr(TriageLevel.ROUTINE, 0.99),
    )
    assert decision.final_level == TriageLevel.EMERGENCY


# ---- Rule 3: low-confidence ROUTINE → PRIORITY ------------------------

def test_rule3_low_conf_escalates_routine_to_priority(arbiter):
    """No rule, classifier = ROUTINE (0.50) → PRIORITY, escalated."""
    decision = arbiter.decide(
        rule_result=_no_rule(),
        classifier_result=_cr(TriageLevel.ROUTINE, 0.50),
    )
    assert decision.final_level == TriageLevel.PRIORITY
    assert decision.escalated_due_to_uncertainty is True


# ---- Rule 4: low-confidence PRIORITY → EMERGENCY ----------------------

def test_rule4_low_conf_escalates_priority_to_emergency(arbiter):
    """No rule, classifier = PRIORITY (0.60) → EMERGENCY, escalated."""
    decision = arbiter.decide(
        rule_result=_no_rule(),
        classifier_result=_cr(TriageLevel.PRIORITY, 0.60),
    )
    assert decision.final_level == TriageLevel.EMERGENCY
    assert decision.escalated_due_to_uncertainty is True


# ---- Rule 5: low-confidence EMERGENCY caps at EMERGENCY ---------------

def test_rule5_low_conf_caps_at_emergency(arbiter):
    """No rule, classifier = EMERGENCY (0.40) → EMERGENCY (cap)."""
    decision = arbiter.decide(
        rule_result=_no_rule(),
        classifier_result=_cr(TriageLevel.EMERGENCY, 0.40),
    )
    assert decision.final_level == TriageLevel.EMERGENCY


# ---- Rule 6: unclear escalates even with high confidence --------------

def test_rule6_unclear_escalates_even_with_high_confidence(arbiter):
    """No rule, classifier = ROUTINE (0.95), is_unclear=True → PRIORITY."""
    decision = arbiter.decide(
        rule_result=_no_rule(),
        classifier_result=_cr(TriageLevel.ROUTINE, 0.95),
        is_unclear=True,
    )
    assert decision.final_level == TriageLevel.PRIORITY
    assert decision.escalated_due_to_uncertainty is True
    assert "unclear" in decision.reason.lower()


# ---- Rule 7: low confidence + unclear escalates exactly ONCE ----------

def test_rule7_low_conf_and_unclear_escalates_once(arbiter):
    """No rule, classifier = ROUTINE (0.50), is_unclear=True → PRIORITY.

    Two uncertainty signals fire (low confidence AND unclear), but the
    arbiter must escalate only once: ROUTINE → PRIORITY (NOT EMERGENCY).
    """
    decision = arbiter.decide(
        rule_result=_no_rule(),
        classifier_result=_cr(TriageLevel.ROUTINE, 0.50),
        is_unclear=True,
    )
    assert decision.final_level == TriageLevel.PRIORITY
    assert decision.escalated_due_to_uncertainty is True


# ---- Rule 8: missing classifier fails safe ----------------------------

def test_rule8a_missing_classifier_no_rule_fails_safe_to_priority(arbiter):
    """No rule + classifier=None → PRIORITY, escalated_due_to_uncertainty=True."""
    decision = arbiter.decide(
        rule_result=_no_rule(),
        classifier_result=None,
    )
    assert decision.final_level == TriageLevel.PRIORITY
    assert decision.escalated_due_to_uncertainty is True


def test_rule8b_missing_classifier_with_emergency_rule_keeps_emergency(arbiter):
    """Rule = EMERGENCY + classifier=None → EMERGENCY (rule floor holds)."""
    decision = arbiter.decide(
        rule_result=_rule(TriageLevel.EMERGENCY),
        classifier_result=None,
    )
    assert decision.final_level == TriageLevel.EMERGENCY