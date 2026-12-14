# src/kill_switch.py
"""Kill switch for pausing automated triage.

Provides a file-and-env-var based kill switch with authorization gating.
Used to pause the automated triage pipeline during incidents, maintenance,
or when humans need to take over.

⚠️ Health-safety warning: when the kill switch is active, the service MUST
stop sending automated triage recommendations and MUST respond with
PAUSED_SAFETY_MESSAGE. This module does not make the underlying system
clinically safe; real-world validation is required before any deployment.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .logger import hash_user_id


# Truthy strings accepted for the MPULSE_PAUSED env var (lower-cased).
_PAUSED_ENV_TRUTHY = {"1", "true", "yes"}


# ─────────────────────────────────────────────────────────────────────────────
# LOCKED SAFETY CONSTANT — DO NOT MODIFY WITHOUT SAFETY REVIEW.
#
# This is the ONLY text a mother sees while automated triage is paused. It
# must:
#   * clearly state that automated triage is paused;
#   * never imply the situation is fine / safe / not serious;
#   * list the danger signs and instruct immediate hospital/clinic visit.
#
# tests/test_kill_switch.py asserts none of FORBIDDEN_PHRASES appear here.
# ─────────────────────────────────────────────────────────────────────────────
PAUSED_SAFETY_MESSAGE: str = (
    "Automated triage is temporarily paused. "
    "Your message has NOT been reviewed by a health worker. "
    "If you or your baby have any danger signs — heavy bleeding, "
    "severe headache, blurred vision, convulsions, reduced baby movement, "
    "or high fever — go to the nearest hospital or clinic immediately. "
    "Do not wait for a reply from this service."
)


def _seed_authorized_from_env() -> set[str]:
    """Build the authorized chat-id set from ALERT_CHAT_ID / ADMIN_CHAT_ID.

    Each var may hold a comma-separated list. Whitespace is stripped and
    empty pieces are ignored. Missing vars contribute nothing.
    """
    ids: set[str] = set()
    for var in ("ALERT_CHAT_ID", "ADMIN_CHAT_ID"):
        raw = os.getenv(var, "")
        for piece in raw.split(","):
            s = piece.strip()
            if s:
                ids.add(s)
    return ids


class KillSwitch:
    """File-and-env-var based kill switch with authorization gating.

    Pause is signalled by EITHER:
      * the MPULSE_PAUSED env var being truthy (``1`` / ``true`` / ``yes``),
      * OR the flag file existing on disk.

    Pause/resume operations require an authorized chat ID. If no authorized
    IDs are configured, :meth:`is_authorized` returns False for everyone —
    fail-closed by design.
    """

    def __init__(
        self,
        flag_file: str | Path = "logs/kill_switch.flag",
        authorized_chat_ids: set[str] | None = None,
    ) -> None:
        self.flag_file = Path(flag_file)
        self.flag_file.parent.mkdir(parents=True, exist_ok=True)

        if authorized_chat_ids is None:
            self._authorized_chat_ids = _seed_authorized_from_env()
        else:
            # Normalize: strip whitespace, drop empties.
            self._authorized_chat_ids = {
                str(cid).strip()
                for cid in authorized_chat_ids
                if str(cid).strip()
            }

    # ---- state ---------------------------------------------------------

    def is_paused(self) -> bool:
        """Return True if env var or flag file says the service is paused."""
        env_paused = (
            os.getenv("MPULSE_PAUSED", "").strip().lower()
            in _PAUSED_ENV_TRUTHY
        )
        return env_paused or self.flag_file.exists()

    # ---- authorization -------------------------------------------------

    def is_authorized(self, chat_id: str | int) -> bool:
        """Return True only if chat_id is in the configured authorized set.

        FAIL CLOSED: if no authorized chat IDs are configured (empty set),
        this returns False for every caller — nobody can pause or resume.
        """
        return str(chat_id).strip() in self._authorized_chat_ids

    # ---- pause / resume ------------------------------------------------

    def pause(self, actor_id: str | int, reason: str = "manual pause") -> dict:
        """Create the pause flag file.

        Raises ``PermissionError`` if ``actor_id`` is not authorized.
        Returns the JSON payload that was written.
        """
        if not self.is_authorized(actor_id):
            raise PermissionError(
                f"chat_id {actor_id!r} is not authorized to pause the kill switch"
            )
        payload = {
            "paused": True,
            "actor_hash": hash_user_id(actor_id),
            "reason": reason,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.flag_file.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        return payload

    def resume(self, actor_id: str | int) -> bool:
        """Remove the pause flag file.

        Raises ``PermissionError`` if ``actor_id`` is not authorized.
        Returns ``not self.is_paused()`` — so callers know whether the
        service is actually unpaused. If the ``MPULSE_PAUSED`` env var is
        still forcing a pause, this returns False even though the flag file
        is gone.
        """
        if not self.is_authorized(actor_id):
            raise PermissionError(
                f"chat_id {actor_id!r} is not authorized to resume the kill switch"
            )
        self.flag_file.unlink(missing_ok=True)
        return not self.is_paused()