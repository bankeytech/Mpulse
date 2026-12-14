"""Tests for src.kill_switch — pause/resume, authorization, safety message."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.kill_switch import KillSwitch, PAUSED_SAFETY_MESSAGE
from src.logger import hash_user_id


# Phrases the PAUSED_SAFETY_MESSAGE must never contain. The message is the
# ONLY text a mother sees while the service is paused, so any phrase that
# could be read as "you are fine / no need to act" is a clinical safety bug.
FORBIDDEN_PHRASES = [
    "you are fine",
    "everything is fine",
    "all is well",
    "nothing to worry",
    "no need to worry",
    "don't worry",
    "do not worry",
    "you are safe",
    "it's safe",
    "it is safe",
    "no problem",
    "not serious",
    "nothing serious",
    "stay at home",
    "wait and see",
    "do not go to hospital",
    "don't go to hospital",
]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Clear pause and authorization env vars so tests are deterministic."""
    for var in ("MPULSE_PAUSED", "ALERT_CHAT_ID", "ADMIN_CHAT_ID"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def flag_path(tmp_path: Path) -> Path:
    return tmp_path / "kill_switch.flag"


# ---- Default state -------------------------------------------------------

def test_unpaused_by_default(flag_path: Path):
    """No flag file and no env var → not paused."""
    ks = KillSwitch(flag_file=flag_path)
    assert ks.is_paused() is False


# ---- Authorization gating ------------------------------------------------

def test_unauthorized_chat_id_raises_on_pause_and_resume(flag_path: Path):
    """A mother's chat ID must be rejected on both pause() and resume()."""
    ks = KillSwitch(
        flag_file=flag_path, authorized_chat_ids={"999", "111"},
    )
    mother_chat_id = "555"

    with pytest.raises(PermissionError):
        ks.pause(mother_chat_id)

    with pytest.raises(PermissionError):
        ks.resume(mother_chat_id)

    # An unauthorized pause attempt must not have created the flag file.
    assert not flag_path.exists()
    assert ks.is_paused() is False


def test_fail_closed_when_authorized_ids_empty(flag_path: Path):
    """Empty authorized set → nobody is authorized (fail closed)."""
    ks = KillSwitch(flag_file=flag_path, authorized_chat_ids=set())

    # Nobody — including a would-be admin id — is authorized.
    assert ks.is_authorized("999") is False
    assert ks.is_authorized(999) is False
    assert ks.is_authorized("111") is False

    with pytest.raises(PermissionError):
        ks.pause("999")
    with pytest.raises(PermissionError):
        ks.resume("999")


# ---- Persistence across restart ------------------------------------------

def test_authorized_pause_persists_across_restart_and_resume_clears(
    flag_path: Path,
):
    """Pause must survive a new KillSwitch instance; resume() must clear it."""
    ks1 = KillSwitch(flag_file=flag_path, authorized_chat_ids={"999"})

    payload = ks1.pause("999", reason="drill")
    assert payload["paused"] is True
    assert payload["reason"] == "drill"
    assert payload["actor_hash"] == hash_user_id("999")
    assert payload["timestamp"]  # non-empty ISO string
    assert flag_path.exists()

    # Verify the file contents match the returned payload.
    on_disk = json.loads(flag_path.read_text(encoding="utf-8"))
    assert on_disk["paused"] is True
    assert on_disk["reason"] == "drill"
    assert on_disk["actor_hash"] == hash_user_id("999")

    # New instance → simulates a process restart.
    ks2 = KillSwitch(flag_file=flag_path, authorized_chat_ids={"999"})
    assert ks2.is_paused() is True

    # resume() returns True when the service is successfully unpaused.
    resumed = ks2.resume("999")
    assert resumed is True
    assert not flag_path.exists()
    assert ks2.is_paused() is False


# ---- PAUSED_SAFETY_MESSAGE -----------------------------------------------

def test_paused_safety_message_directs_to_hospital_and_no_forbidden():
    """Message must instruct hospital visit and contain zero 'fine' phrasing."""
    msg = PAUSED_SAFETY_MESSAGE
    lower = msg.lower()

    # Clearly states automated triage is paused.
    assert "pause" in lower or "paused" in lower
    assert "automated" in lower or "triage" in lower

    # Directs to hospital / clinic with urgency.
    assert "hospital" in lower or "clinic" in lower
    assert "immediately" in lower

    # Mentions every danger sign the spec calls out.
    for sign_substring in (
        "bleeding",
        "headache",
        "vision",
        "convulsion",
        "movement",
        "fever",
    ):
        assert sign_substring in lower, (
            f"danger sign not mentioned: {sign_substring!r}"
        )

    # Contains none of the forbidden "you're fine" style phrases.
    for phrase in FORBIDDEN_PHRASES:
        assert phrase not in lower, (
            f"forbidden phrase present in PAUSED_SAFETY_MESSAGE: {phrase!r}"
        )


# ---- Env-var behaviors (bonus coverage) ----------------------------------

def test_mpulse_paused_env_var_truthy_values(flag_path: Path, monkeypatch):
    ks = KillSwitch(flag_file=flag_path)

    for truthy in ("1", "true", "TRUE", "True", "yes", "YES", "  yes  "):
        monkeypatch.setenv("MPULSE_PAUSED", truthy)
        assert ks.is_paused() is True, f"expected paused for {truthy!r}"

    for falsy in ("", "0", "false", "no", "off", "   "):
        monkeypatch.setenv("MPULSE_PAUSED", falsy)
        assert ks.is_paused() is False, f"expected unpaused for {falsy!r}"


def test_resume_returns_false_when_env_still_pauses(
    flag_path: Path, monkeypatch,
):
    """resume() reports whether the service is actually unpaused.

    When MPULSE_PAUSED is set, resume() clears the flag file but returns
    False — the env var is still forcing a pause.
    """
    ks = KillSwitch(flag_file=flag_path, authorized_chat_ids={"999"})
    ks.pause("999")
    assert ks.is_paused() is True

    # Env var now forces a pause independently of the flag file.
    monkeypatch.setenv("MPULSE_PAUSED", "1")

    resumed = ks.resume("999")
    assert resumed is False         # env var still forcing pause
    assert not flag_path.exists()   # flag file removed regardless
    assert ks.is_paused() is True   # still paused via env


def test_authorized_ids_seeded_from_env(flag_path: Path, monkeypatch):
    """When authorized_chat_ids is None, IDs come from ALERT_CHAT_ID / ADMIN_CHAT_ID."""
    monkeypatch.setenv("ALERT_CHAT_ID", "111, 222")
    monkeypatch.setenv("ADMIN_CHAT_ID", "333")
    ks = KillSwitch(flag_file=flag_path)

    assert ks.is_authorized("111") is True
    assert ks.is_authorized("222") is True
    assert ks.is_authorized("333") is True
    assert ks.is_authorized("999") is False