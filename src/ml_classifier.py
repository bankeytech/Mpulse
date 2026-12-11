"""Sklearn-backed stand-in triage classifier.

Wraps the TF-IDF + LogisticRegression pipeline saved by
`scripts/train_classifier.py` and exposes it in the same shape as the
deterministic classifier in `src/classifier.py`.

`src/classifier.py` is intentionally left untouched so existing tests keep
passing. This module is additive.

⚠️ Health-safety warning: this is a synthetic-data stand-in. It is not
clinically validated and must never be used for real patient triage without
substantial external validation, clinical review, and regulatory oversight.

⚠️ Cloud / supply-chain security warning (joblib.load):
    joblib serialises with Python pickle under the hood. Loading a .joblib
    artifact from an untrusted or tampered source executes arbitrary code on
    unpickle. In production:
      * Store the artifact in a private S3 / GCS bucket with IAM restricted
        to the inference role only.
      * Pass `expected_sha256=` to this constructor so a swapped or corrupted
        artifact is rejected before joblib touches it.
      * Prefer signed artifacts / build-time baked images over runtime pulls.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import joblib

# Prefer the flat schema surface. Fall back to classifier only if the project
# hasn't adopted src/schemas.py yet. Both paths are covered so tests that
# already import from `src.classifier` are unaffected.
try:
    from .schemas import ClassifierResult, TriageLevel
except ImportError:  # pragma: no cover — path-resolution / legacy fallback
    from .classifier import ClassifierResult, TriageLevel

_DEFAULT_MODEL_PATH = Path("models/standin_classifier.joblib")


class SklearnTriageClassifier:
    """Thin wrapper around a saved sklearn text-classification pipeline."""

    def __init__(
        self,
        model_path: str | Path = _DEFAULT_MODEL_PATH,
        *,
        expected_sha256: str | None = None,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. "
                f"Run `python scripts/train_classifier.py` first."
            )

        # Optional integrity gate — recommended for any non-local artifact.
        if expected_sha256 is not None:
            actual = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
            if actual.lower() != expected_sha256.lower():
                raise ValueError(
                    f"Model artifact failed SHA-256 integrity check.\n"
                    f"  path     : {self.model_path}\n"
                    f"  expected : {expected_sha256}\n"
                    f"  actual   : {actual}\n"
                    f"Refusing to joblib.load() an unverified pickle."
                )

        self._pipeline = joblib.load(self.model_path)

    @property
    def pipeline(self):
        """Expose the underlying sklearn Pipeline (read-only use for tests/debug)."""
        return self._pipeline

    @property
    def classes(self) -> list[str]:
        """Class labels the loaded model was trained on."""
        return [str(c) for c in self._pipeline.classes_]

    # ---- Core prediction API ---------------------------------------------
    def predict_proba_map(self, text: str) -> dict[str, float]:
        """Return per-class probabilities for a single text.

        Example: {"EMERGENCY": 0.78, "PRIORITY": 0.17, "ROUTINE": 0.05}

        NOTE on empty / whitespace-only input:
            TfidfVectorizer emits an all-zero feature vector for blank input,
            so LogisticRegression falls back to its intercept — typically
            ~0.33 per class. Those numbers look like real probabilities but
            carry zero information. Safety-critical callers should use
            `classify_text()`, which returns an explicit zero-signal
            (ROUTINE, confidence=0.0) so `SafetyArbiter` can escalate cleanly.
        """
        if not isinstance(text, str):
            raise TypeError(
                f"text must be a str, got {type(text).__name__}"
            )
        proba_row = self._pipeline.predict_proba([text])[0]
        return {
            str(label): float(prob)
            for label, prob in zip(self._pipeline.classes_, proba_row)
        }

    def classify_text(self, text: str) -> ClassifierResult:
        """Pick the highest-probability class and return a ClassifierResult.

        Empty / whitespace-only text returns:
            ClassifierResult(level=TriageLevel.ROUTINE, confidence=0.0)
        This is an explicit zero-signal, not a real prediction — the Safety
        Arbiter is expected to escalate any result with confidence == 0.0.
        """
        if not isinstance(text, str):
            raise TypeError(
                f"text must be a str, got {type(text).__name__}"
            )

        # Zero-signal guard: no usable input means no usable prediction.
        if not text.strip():
            return ClassifierResult(
                level=TriageLevel.ROUTINE,
                confidence=0.0,
            )

        prob_map = self.predict_proba_map(text)
        if not prob_map:
            raise RuntimeError("Pipeline returned no class probabilities.")

        best_label = max(prob_map, key=prob_map.get)
        best_prob = prob_map[best_label]

        try:
            level = TriageLevel[best_label]
        except KeyError:
            level = TriageLevel(best_label)

        return ClassifierResult(level=level, confidence=round(float(best_prob), 4))