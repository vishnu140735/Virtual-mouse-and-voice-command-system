"""Unit tests for UX Step 4: Settings Save, Live Pinch Calibration, and Tray Hooks."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app_ui.settings_dialog import compute_calibrated_pinch_ratio, enumerate_microphones
from app_ui.tray import TrayController
from utils.config import load_config, save_config


def test_save_and_reload_config(tmp_path):
    cfg = load_config()
    cfg["vision"]["base_pinch_ratio"] = 0.41
    cfg["display"]["audio_feedback"] = False

    out = save_config(cfg, tmp_path / "custom.yaml")
    reloaded = load_config(out)
    assert reloaded["vision"]["base_pinch_ratio"] == 0.41
    assert reloaded["display"]["audio_feedback"] is False


def test_calibrated_pinch_ratio_calculation_and_clamping():
    # With pinch + rest samples -> midpoint
    assert compute_calibrated_pinch_ratio([0.20, 0.24], [0.50, 0.54]) == 0.37
    # Clamps lower and upper bounds safely
    assert compute_calibrated_pinch_ratio([0.05]) == 0.18
    assert compute_calibrated_pinch_ratio([0.80]) == 0.65


def test_enumerate_microphones_lists_input_devices():
    fake_devs = [
        {"name": "Speakers", "max_input_channels": 0},
        {"name": "USB Mic", "max_input_channels": 2},
    ]
    with patch("sounddevice.query_devices", return_value=fake_devs):
        mics = enumerate_microphones()
    assert mics[0] == (None, "System Default")
    assert mics[1] == (1, "[1] USB Mic")


def test_tray_controller_accepts_settings_and_cheat_sheet_callbacks():
    on_settings = MagicMock()
    on_cheat = MagicMock()
    tray = TrayController(
        on_start=MagicMock(return_value=True),
        on_stop=MagicMock(),
        on_quit=MagicMock(),
        on_settings=on_settings,
        on_cheat_sheet=on_cheat,
    )
    assert tray.on_settings is on_settings
    assert tray.on_cheat_sheet is on_cheat
