"""Unit tests for the Minimalist White Asymmetrical Bento Dashboard UI."""

from __future__ import annotations

from unittest.mock import patch

from app_ui.dashboard import BENTO_LAYOUT, BENTO_THEME, BentoDashboard


def test_bento_theme_is_strictly_white_light():
    # Ensure white / light surfaces and zero dark backgrounds
    assert BENTO_THEME["card_bg"] == "#FFFFFF"
    assert BENTO_THEME["canvas_bg"] == "#F8FAFC"
    assert BENTO_THEME["text_primary"] == "#0F172A"


def test_bento_layout_is_asymmetrical_5_card_grid():
    assert set(BENTO_LAYOUT.keys()) == {
        "camera_hero",
        "status_card",
        "safety_card",
        "activity_wide",
        "controls_card",
    }
    # Hero is 2x2 while side cards are 1x1 and activity feed is 1x2
    assert BENTO_LAYOUT["camera_hero"] == (0, 0, 2, 2)
    assert BENTO_LAYOUT["activity_wide"] == (2, 0, 1, 2)
    assert BENTO_LAYOUT["status_card"] == (0, 2, 1, 1)


def test_bento_dashboard_state_and_confirm_expiry():
    dash = BentoDashboard()
    dash.set_tracking_running(True)
    dash.set_vision_state(True, "move", hold_progress=0.5)
    dash.set_audio_mode("command")
    dash.set_active_app("Browser")
    dash.push_event("audio: scroll_down")
    dash.set_confirm_pending("close_window", timeout_sec=4.0, now=10.0)

    snap = dash.get_snapshot(now=11.0)
    assert snap["tracking_running"] is True
    assert snap["vision_active"] is True
    assert snap["audio_mode"] == "command"
    assert snap["active_app"] == "Browser"
    assert snap["confirm_action"] == "close_window"
    assert snap["confirm_remaining_sec"] == 3.0
    assert any("scroll_down" in ev for ev in snap["recent_events"])

    expired = dash.get_snapshot(now=15.0)
    assert expired["confirm_action"] is None


def test_bento_dashboard_handles_missing_tkinter():
    dash = BentoDashboard()
    with patch.dict("sys.modules", {"tkinter": None}):
        assert dash.run_blocking() is False
