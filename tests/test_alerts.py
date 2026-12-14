"""Tests for src.alerts — CHEW keyboard, case tracking, and re-alert logic."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.alerts import (
    CHEW_STATUS_ACTIONS,
    CaseAlertTracker,
    build_chew_keyboard,
)
from src.logger import hash_user_id
from src.schemas import TriageLevel


@pytest.fixture(autouse=True)
def _clean_timeout_env(monkeypatch):
    """Ensure tracker defaults are deterministic (spec: 30s / 60s)."""
    monkeypatch.delenv("EMERGENCY_ACK_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("PRIORITY_ACK_TIMEOUT_SECONDS", raising=False)


def _t0() -> datetime:
    return datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


# ---- build_chew_keyboard -------------------------------------------------

def test_build_chew_keyboard_has_four_buttons_with_valid_callbacks():
    kb = build_chew_keyboard("abc12345")
    assert "inline_keyboard" in kb
    rows = kb["inline_keyboard"]
    assert len(rows) == 2
    assert all(len(row) == 2 for row in rows)

    buttons = [btn for row in rows for btn in row]
    assert len(buttons) == 4

    callbacks = {btn["callback_data"] for btn in buttons}
    assert callbacks == {
        "ack:abc12345",
        "called:abc12345",
        "referred:abc12345",
        "resolved:abc12345",
    }
    for cb in callbacks:
        action, _, case_id = cb.partition(":")
        assert action in CHEW_STATUS_ACTIONS
        assert case_id == "abc12345"


# ---- overdue progression -------------------------------------------------

def test_pending_emergency_overdue_progression_and_ack_stops_it():
    tracker = CaseAlertTracker()
    t0 = _t0()

    case = tracker.register(
        "abc12345", "hash-xyz", TriageLevel.EMERGENCY, now=t0,
    )
    assert case.status == "PENDING"
    assert case.ack_timeout_seconds == 30.0

    # t0 + 10s: NOT overdue (10 < 30)
    assert tracker.get_overdue_cases(now=t0 + timedelta(seconds=10)) == []

    # t0 + 35s: overdue (35 >= 30)
    overdue = tracker.get_overdue_cases(now=t0 + timedelta(seconds=35))
    assert overdue == [case]

    # Ack via callback — status flips to ACKNOWLEDGED
    acked, confirmation = tracker.apply_callback(
        "ack:abc12345",
        actor_id=999,
        now=t0 + timedelta(seconds=36),
    )
    assert acked.status == "ACKNOWLEDGED"
    assert "abc12345" in confirmation

    # Acked case no longer appears in overdue list, at any time.
    assert tracker.get_overdue_cases(now=t0 + timedelta(seconds=40)) == []
    assert tracker.get_overdue_cases(now=t0 + timedelta(days=1)) == []


# ---- actor hashing & status chain ---------------------------------------

def test_apply_callback_hashes_actor_id_and_chains_statuses():
    tracker = CaseAlertTracker()
    t0 = _t0()
    tracker.register("abc12345", "hash-xyz", TriageLevel.EMERGENCY, now=t0)

    # ack: actor_id=999 must be stored as hash_user_id(999) — never raw.
    case, _ = tracker.apply_callback("ack:abc12345", actor_id=999, now=t0)
    entry = case.history[-1]
    assert entry["status"] == "ACKNOWLEDGED"
    assert entry["actor_hash"] == hash_user_id(999)
    assert entry["actor_hash"] != "999"
    assert entry["actor_hash"] != 999
    # Raw value must not appear as an actor_hash in any history entry.
    for h in case.history:
        assert h.get("actor_hash") != "999"

    # Chain ack → called → referred → resolved
    case, _ = tracker.apply_callback("called:abc12345", actor_id=1000, now=t0)
    assert case.status == "CALLED"
    case, _ = tracker.apply_callback(
        "referred:abc12345", actor_id=1001, now=t0,
    )
    assert case.status == "REFERRED"
    case, _ = tracker.apply_callback(
        "resolved:abc12345", actor_id=1002, now=t0,
    )
    assert case.status == "RESOLVED"

    statuses = [h["status"] for h in case.history]
    assert statuses == ["ACKNOWLEDGED", "CALLED", "REFERRED", "RESOLVED"]
    assert [h["actor_hash"] for h in case.history] == [
        hash_user_id(999),
        hash_user_id(1000),
        hash_user_id(1001),
        hash_user_id(1002),
    ]


# ---- re-alert cap & ROUTINE behaviour -----------------------------------

def test_realerts_stop_at_max_and_routine_never_overdue():
    tracker = CaseAlertTracker()
    t0 = _t0()
    case = tracker.register(
        "em-123", "hash-xyz", TriageLevel.EMERGENCY, now=t0,
    )
    assert case.max_realerts == 3

    # Three realerts are allowed; each is triggered after ack_timeout has
    # elapsed since last_alerted_at.
    for i in range(case.max_realerts):
        trigger_at = t0 + timedelta(seconds=35 + i * 35)
        overdue = tracker.get_overdue_cases(now=trigger_at)
        assert case in overdue, f"expected overdue at step {i}"
        tracker.mark_realerted("em-123", now=trigger_at)

    assert case.realert_count == case.max_realerts

    # At max realerts → no longer overdue even a year later.
    assert case not in tracker.get_overdue_cases(
        now=t0 + timedelta(days=365),
    )

    # ROUTINE case: ack_timeout_seconds is None → never overdue.
    routine = tracker.register(
        "rt-456", "hash-xyz", TriageLevel.ROUTINE, now=t0,
    )
    assert routine.ack_timeout_seconds is None
    assert routine not in tracker.get_overdue_cases(
        now=t0 + timedelta(days=365),
    )


# ---- malformed callback ------------------------------------------------

def test_malformed_callback_raises_value_error():
    tracker = CaseAlertTracker()
    t0 = _t0()
    tracker.register("abc12345", "hash-xyz", TriageLevel.EMERGENCY, now=t0)

    # No colon at all
    with pytest.raises(ValueError):
        tracker.apply_callback("no-colon-here", actor_id=1, now=t0)

    # Empty string
    with pytest.raises(ValueError):
        tracker.apply_callback("", actor_id=1, now=t0)

    # Unknown action
    with pytest.raises(ValueError):
        tracker.apply_callback("bogus:abc12345", actor_id=1, now=t0)

    # Missing case_id after the colon
    with pytest.raises(ValueError):
        tracker.apply_callback("ack:", actor_id=1, now=t0)

    # Unknown case_id
    with pytest.raises(ValueError):
        tracker.apply_callback("ack:unknown-id", actor_id=1, now=t0)