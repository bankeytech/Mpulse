import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.schemas import (
    ArbiterDecision,
    CaseSummary,
    ClassifierResult,
    RuleResult,
)


def hash_user_id(user_id: str | int) -> str:
    """Return the first 12 characters of a salted SHA-256 hex digest of the user_id."""
    salt = os.getenv("LOG_HASH_SALT", "mpulse-dev-salt")
    digest = hashlib.sha256(f"{salt}:{user_id}".encode("utf-8")).hexdigest()
    return digest[:12]


class AuditLogger:
    def __init__(self, log_file: str | Path = "logs/audit.jsonl"):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def log_triage_event(
        self,
        user_id: str | int,
        rule_result: RuleResult,
        classifier_result: Optional[ClassifierResult],
        decision: ArbiterDecision,
        summary: Optional[CaseSummary] = None,
    ) -> dict:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_hash": hash_user_id(user_id),
            "rule_triggered": rule_result.triggered,
            "matched_rules": rule_result.matched_rules,
            "classifier_level": (
                classifier_result.level.name if classifier_result else None
            ),
            "confidence": (
                classifier_result.confidence if classifier_result else None
            ),
            "final_level": decision.final_level.name,
            "escalated_due_to_uncertainty": decision.escalated_due_to_uncertainty,
            "reason": decision.reason,
            "chief_complaint": (
                summary.chief_complaint if summary else None
            ),
        }

        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        return record