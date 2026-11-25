
"""Triage classification logic for maternal health case summaries."""

from __future__ import annotations

from src.schemas import CaseSummary, ClassifierResult, TriageLevel


class TriageClassifier:
    """Rule-based triage classifier with calibrated confidence scoring.

    The classifier normalizes free-text severity labels, applies a small set of
    clinically-motivated rules to derive a :class:`TriageLevel`, and produces a
    confidence score that reflects how much relevant clinical evidence was
    available.
    """

    _VALID_SEVERITIES = frozenset({"mild", "moderate", "severe"})

    def classify(self, summary: CaseSummary) -> ClassifierResult:
        # 1. Normalize the reported severity.
        severity = self._normalize_severity(summary.severity_reported)

        # 2. Determine the triage level.
        level = self._determine_level(summary, severity)

        # 3. Compute a calibrated confidence.
        confidence = self._compute_confidence(summary, severity)

        return ClassifierResult(level=level, confidence=confidence)

    @staticmethod
    def _normalize_severity(raw: str | None) -> str | None:
        if raw is None:
            return None
        normalized = raw.strip().lower()
        return normalized or None

    def _determine_level(
        self, summary: CaseSummary, severity: str | None
    ) -> TriageLevel:
        danger_signs = summary.danger_signs

        # Emergency: any danger sign, or explicitly severe.
        if danger_signs or severity == "severe":
            return TriageLevel.EMERGENCY

        # Priority: moderate, prolonged symptoms, or late third trimester.
        if severity == "moderate":
            return TriageLevel.PRIORITY
        if summary.duration_hours is not None and summary.duration_hours >= 24:
            return TriageLevel.PRIORITY
        if (
            summary.gestational_weeks is not None
            and summary.gestational_weeks >= 36
        ):
            return TriageLevel.PRIORITY

        # Routine: no elevated-risk signals detected.
        return TriageLevel.ROUTINE

    def _compute_confidence(
        self, summary: CaseSummary, severity: str | None
    ) -> float:
        # A danger sign alone is an unambiguous emergency signal.
        if summary.danger_signs:
            return round(min(0.95, 1.0), 2)

        confidence = 0.50

        if severity in self._VALID_SEVERITIES:
            confidence += 0.15
        if summary.duration_hours is not None:
            confidence += 0.15
        if summary.gestational_weeks is not None:
            confidence += 0.10
        if summary.is_complete is True:
            confidence += 0.10

        return round(min(confidence, 1.0), 2)