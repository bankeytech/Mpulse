# data/ — SYNTHETIC DEMO DATA ONLY

⚠️ **Every file in this directory is synthetic demo data. None of it is real
patient data.**

- `synthetic_triage.csv` — 180 balanced synthetic triage messages
  (60 EMERGENCY / 60 PRIORITY / 60 ROUTINE) used to build the stand-in classifier.
- `synthetic_train.csv` — 80% stratified training split (written by `scripts/split_dataset.py`).
- `synthetic_test.csv`  — 20% **locked** hold-out test split. **Never train or tune on this file.**

Every row carries `is_synthetic=true` so the dataset can never be mistaken for
real patient data.

High accuracy on this dataset is **not** evidence of clinical safety. It misses
real Nigerian English/Pidgin phrasing, dialect differences, multi-symptom noise,
and rare clinical presentations. Emergency recall (false negatives) — not overall
accuracy — is the metric that matters most in maternal health.