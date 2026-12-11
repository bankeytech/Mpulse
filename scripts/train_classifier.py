#!/usr/bin/env python3
"""Train, evaluate, and save the stand-in TF-IDF + LogisticRegression triage model.

Reads:   data/synthetic_train.csv  (fit ONLY on this)
         data/synthetic_test.csv   (evaluate ONLY on this — never fit/tune on it)
Writes:  models/standin_classifier.joblib

⚠️ Health-safety warning: all data here is SYNTHETIC demo data. High accuracy
on this split is NOT evidence of clinical safety. This model is a stand-in
inside a deterministic Rule Engine + Safety Arbiter. Emergency recall (false
negatives) — not overall accuracy — is the metric that matters most in
maternal health.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_PATH = DATA_DIR / "synthetic_train.csv"
TEST_PATH = DATA_DIR / "synthetic_test.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "standin_classifier.joblib"

LABELS = ["EMERGENCY", "PRIORITY", "ROUTINE"]

DISCLAIMER = (
    "\n" + "=" * 72 + "\n"
    "⚠️  DISCLAIMER — SYNTHETIC METRICS ARE NOT CLINICAL-SAFETY EVIDENCE\n"
    + "=" * 72 + "\n"
    "This model is a synthetic-data stand-in. High accuracy here does NOT\n"
    "validate real-world safety and must never be presented as such. In\n"
    "maternal health the metric that matters most is EMERGENCY RECALL\n"
    "(false negatives) — not overall accuracy. The classifier must always\n"
    "sit inside the deterministic Rule Engine + Safety Arbiter.\n"
    + "=" * 72
)


def load_split(path: Path) -> tuple[list[str], list[str]]:
    """Load (texts, labels) from a split CSV; refuse any non-synthetic row."""
    if not path.exists():
        raise SystemExit(
            f"Missing split file: {path}\n"
            f"Run `python scripts/split_dataset.py` first."
        )

    texts: list[str] = []
    labels: list[str] = []

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise SystemExit(f"{path} has no header row")

        for line_no, row in enumerate(reader, start=2):
            is_synthetic = (row.get("is_synthetic") or "").strip().lower()
            if is_synthetic != "true":
                raise SystemExit(
                    f"{path} line {line_no}: refusing to load non-synthetic row "
                    f"(id={row.get('id')!r}, is_synthetic={row.get('is_synthetic')!r})"
                )
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip()
            if not text:
                raise SystemExit(f"{path} line {line_no}: empty text (id={row.get('id')!r})")
            if label not in LABELS:
                raise SystemExit(
                    f"{path} line {line_no}: invalid label {label!r} "
                    f"(expected one of {LABELS})"
                )
            texts.append(text)
            labels.append(label)

    if not texts:
        raise SystemExit(f"{path} contains no data rows")
    return texts, labels


def main() -> int:
    train_texts, train_labels = load_split(TRAIN_PATH)
    test_texts, test_labels = load_split(TEST_PATH)

    print(f"Loaded {len(train_texts)} train rows and {len(test_texts)} test rows.")
    print("All rows verified is_synthetic == 'true'.\n")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("clf",   LogisticRegression(max_iter=1000, random_state=42)),
    ])

    pipeline.fit(train_texts, train_labels)

    model_classes = list(pipeline.classes_)
    print(f"Fitted model classes: {model_classes}")
    if set(model_classes) != set(LABELS):
        print(
            f"⚠️  WARNING: model classes {model_classes} do not match expected "
            f"{LABELS}. Check your training data."
        )
    print()

    preds = pipeline.predict(test_texts)

    print("=" * 72)
    print("Classification report  (LOCKED hold-out test split — synthetic data)")
    print("=" * 72)
    # NOTE: zero_division=0 suppresses UndefinedMetricWarning when a class has
    # zero predictions (possible on small held-out splits). Precision/recall
    # for that class will show 0.000 instead — the explicit warning line
    # below still counts the misses, so nothing is silently hidden.
    print(classification_report(
        test_labels,
        preds,
        labels=LABELS,
        digits=3,
        zero_division=0,
    ))

    print("=" * 72)
    print("Confusion matrix  (rows = actual, cols = predicted)")
    print(f"Label order: {LABELS}")
    print("=" * 72)
    cm = confusion_matrix(test_labels, preds, labels=LABELS)
    cm_list = cm.tolist()
    col_w = 12
    header = "actual \\ pred".ljust(16) + "".join(
        str(lbl).rjust(col_w) for lbl in LABELS
    )
    print(header)
    for i, row_label in enumerate(LABELS):
        row_cells = "".join(str(cm_list[i][j]).rjust(col_w) for j in range(len(LABELS)))
        print(row_label.ljust(16) + row_cells)
    print()

    critical_misses = sum(
        1 for actual, pred in zip(test_labels, preds)
        if actual == "EMERGENCY" and pred == "ROUTINE"
    )
    any_missed_emergency = sum(
        1 for actual, pred in zip(test_labels, preds)
        if actual == "EMERGENCY" and pred != "EMERGENCY"
    )
    n_emergency = sum(1 for t in test_labels if t == "EMERGENCY")

    print("-" * 72)
    print(f"EMERGENCY rows in test split              : {n_emergency}")
    print(f"CRITICAL MISSES  (EMERGENCY → ROUTINE)    : {critical_misses}")
    print(f"All missed emergencies (EMERGENCY → any)  : {any_missed_emergency}")
    print("-" * 72)

    print(DISCLAIMER)
    print()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved trained pipeline -> {MODEL_PATH}")

    return 0


if __name__ == "__main__":
    sys.exit(main())