"""Unit tests for UX Step 1: Floating Status Pill & Confirmation Banner."""

from __future__ import annotations

from unittest.mock import patch

from app_ui.hud import FloatingHUD
from utils.config import load_config


def test_hud_config_defaults():
    cfg = load_config()
    assert cfg["display"]["show_hud"] is True
    assert cfg["display"]["hud_position"] == "top-right"
    assert 0.5 <= cfg["display"]["hud_opacity"] <= 1.0


def test_hud_state_updates_and_formatting():
    hud = FloatingHUD()
    hud.set_vision_state(True, "move")
    hud.set_audio_mode("command")

    snap = hud.get_snapshot(now=10.0)
    assert snap["vision_active"] is True
    assert snap["gesture_label"] == "move"
    assert snap["audio_mode"] == "command"

    lines = hud.format_status_lines(snap)
    assert "ACTIVE" in lines["pill"]
    assert "COMMAND" in lines["pill"]
    assert lines["banner"] == ""


def test_hud_confirmation_banner_and_expiry():
    hud = FloatingHUD()
    hud.set_confirm_pending("close_window", timeout_sec=4.0, now=100.0)

    snap = hud.get_snapshot(now=101.5)
    assert snap["confirm_action"] == "close_window"
    assert snap["confirm_remaining_sec"] == 2.5

    lines = hud.format_status_lines(snap)
    assert "CONFIRM CLOSE WINDOW (2.5s)" in lines["banner"]
    assert "YES" in lines["banner"]

    # After deadline, confirmation banner expires cleanly
    expired = hud.get_snapshot(now=105.0)
    assert expired["confirm_action"] is None


def test_hud_toast_expiry():
    hud = FloatingHUD()
    hud.set_toast("Confirmed & Executed", duration_sec=1.5, now=50.0)
    assert hud.get_snapshot(now=50.5)["toast_message"] == "Confirmed & Executed"
    assert hud.get_snapshot(now=52.0)["toast_message"] is None


def test_hud_degrades_gracefully_when_tkinter_missing():
    hud = FloatingHUD()
    with patch.dict("sys.modules", {"tkinter": None}):
        assert hud.start() is False
    hud.stop()
