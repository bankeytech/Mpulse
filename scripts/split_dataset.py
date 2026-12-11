#!/usr/bin/env python3
"""Create a locked, stratified hold-out test split for the synthetic triage dataset.

Reads:   data/synthetic_triage.csv
Writes:  data/synthetic_train.csv   (80%, used for training)
         data/synthetic_test.csv    (20%, LOCKED — never train or tune on it)

Every row is validated:
  * is_synthetic must be "true" (case-insensitive)
  * label must be one of {EMERGENCY, PRIORITY, ROUTINE}
  * text must be non-empty
  * exact duplicate text (case-insensitive) raises an error (prevents leakage)

⚠️ Health-safety warning: all data here is SYNTHETIC demo data. It is NOT real
patient data and must never be used for clinical decision-making. High accuracy
on this data is NOT evidence of clinical safety; emergency recall (false
negatives) is the metric that matters most in maternal health.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

VALID_LABELS = {"EMERGENCY", "PRIORITY", "ROUTINE"}
FIELDNAMES = ["id", "text", "label", "stage", "variation_type", "is_synthetic"]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INPUT_PATH = DATA_DIR / "synthetic_triage.csv"
TRAIN_PATH = DATA_DIR / "synthetic_train.csv"
TEST_PATH = DATA_DIR / "synthetic_test.csv"


def load_and_validate(path: Path) -> list[dict]:
    """Read the CSV and enforce the synthetic-only contract."""
    if not path.exists():
        raise SystemExit(f"Input file not found: {path}")

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise SystemExit(f"{path} is empty or missing a header row")
        missing = [c for c in FIELDNAMES if c not in reader.fieldnames]
        if missing:
            raise SystemExit(f"{path} is missing required columns: {missing}")
        rows = list(reader)

    if not rows:
        raise SystemExit(f"{path} contains no data rows")

    seen_ids: set[str] = set()
    seen_texts: dict[str, str] = {}  # lowercased text -> id (for dup detection)

    for line_no, row in enumerate(rows, start=2):  # header is line 1
        sample_id = (row.get("id") or "").strip()

        # 1) is_synthetic must be true
        if (row.get("is_synthetic") or "").strip().lower() != "true":
            raise SystemExit(
                f"Line {line_no} (id={sample_id!r}): is_synthetic must be 'true'"
            )

        # 2) label must be valid
        label = (row.get("label") or "").strip()
        if label not in VALID_LABELS:
            raise SystemExit(
                f"Line {line_no} (id={sample_id!r}): invalid label {label!r}; "
                f"expected one of {sorted(VALID_LABELS)}"
            )

        # 3) text must be non-empty
        text = (row.get("text") or "").strip()
        if not text:
            raise SystemExit(f"Line {line_no} (id={sample_id!r}): empty text")

        # 4) sample_id must be unique
        if sample_id in seen_ids:
            raise SystemExit(f"Line {line_no}: duplicate id {sample_id!r}")
        seen_ids.add(sample_id)

        # 5) exact duplicate text (case-insensitive) is forbidden
        key = text.lower()
        if key in seen_texts:
            raise SystemExit(
                f"Line {line_no}: duplicate text (case-insensitive) between "
                f"id={seen_texts[key]!r} and id={sample_id!r}: {text!r}"
            )
        seen_texts[key] = sample_id

    return rows


def class_counts(rows: list[dict]) -> dict[str, int]:
    counts = {label: 0 for label in sorted(VALID_LABELS)}
    for row in rows:
        counts[row["label"]] += 1
    return counts


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    rows = load_and_validate(INPUT_PATH)
    labels = [row["label"] for row in rows]

    train_rows, test_rows = train_test_split(
        rows,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    # Defensive: guarantee no text leaks across the split
    train_texts = {r["text"].strip().lower() for r in train_rows}
    test_texts = {r["text"].strip().lower() for r in test_rows}
    overlap = train_texts & test_texts
    if overlap:
        raise SystemExit(
            f"Text overlap detected between train and test splits: "
            f"{sorted(overlap)[:3]} ..."
        )

    write_csv(TRAIN_PATH, train_rows)
    write_csv(TEST_PATH, test_rows)

    print(f"Wrote {len(train_rows):3d} rows -> {TRAIN_PATH}")
    print(f"Wrote {len(test_rows):3d} rows -> {TEST_PATH}")
    print(f"Train class counts: {class_counts(train_rows)}")
    print(f"Test  class counts: {class_counts(test_rows)}")
    print()
    print("⚠️  SYNTHETIC DEMO DATA ONLY — not for clinical use.")
    return 0


if __name__ == "__main__":
    sys.exit(main())