"""Unit tests for Phase 9: Version, System Tray Controller, and First-Run Setup Wizard."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from app_ui.setup_wizard import (
    is_first_run,
    mark_setup_complete,
    run_setup_wizard,
)
from app_ui.tray import TrayController, build_tray_icon_image
from utils.config import load_config
from utils.health_check import ComponentStatus, HealthReport
from version import APP_NAME, __version__


class TestVersionMetadata:

    def test_semver_1_0_0(self):
        assert __version__ == "1.0.0"
        assert APP_NAME == "VirtualMouse"


class TestTrayController:

    def test_tray_icon_image_generation(self):
        img_on = build_tray_icon_image(running=True, size=64)
        img_off = build_tray_icon_image(running=False, size=64)
        assert img_on.size == (64, 64)
        assert img_off.size == (64, 64)
        assert img_on.mode == "RGBA"

    def test_start_stop_quit_lifecycle(self):
        started = MagicMock(return_value=True)
        stopped = MagicMock()
        quitted = MagicMock()

        tray = TrayController(on_start=started, on_stop=stopped, on_quit=quitted)
        assert not tray.is_running

        assert tray.start_engine() is True
        assert tray.is_running is True
        started.assert_called_once()

        # Starting again is a no-op
        assert tray.start_engine() is True
        started.assert_called_once()

        tray.stop_engine()
        assert not tray.is_running
        stopped.assert_called_once()

        # Quit after stop should call on_quit once
        tray.quit_app()
        quitted.assert_called_once()

    def test_quit_stops_running_engine_first(self):
        tray = TrayController(
            on_start=MagicMock(return_value=True),
            on_stop=MagicMock(),
            on_quit=MagicMock(),
        )
        tray.start_engine()
        tray.quit_app()
        assert not tray.is_running
        tray.on_stop.assert_called_once()
        tray.on_quit.assert_called_once()


class TestFirstRunWizard:

    def test_first_run_marker_lifecycle(self, tmp_path):
        with patch.dict("os.environ", {"APPDATA": str(tmp_path)}):
            assert is_first_run() is True
            marker = mark_setup_complete(calibration_done=True)
            assert marker.exists()
            assert is_first_run() is False
            data = json.loads(marker.read_text(encoding="utf-8"))
            assert data["version"] == "1.0.0"
            assert data["calibration_done"] is True

    def test_headless_wizard_downloads_missing_models_and_marks_complete(self, tmp_path):
        cfg = load_config()
        report = HealthReport(
            camera=ComponentStatus("webcam", True, "OK"),
            microphone=ComponentStatus("microphone", True, "OK"),
            hand_landmarker_model=ComponentStatus("mediapipe_hands", False, "Missing"),
            vosk_model=ComponentStatus("vosk_model", False, "Missing"),
            whisper_model=ComponentStatus("whisper_model", False, "Missing"),
        )
        with patch.dict("os.environ", {"APPDATA": str(tmp_path)}), \
             patch("app_ui.setup_wizard.run_health_check", return_value=report), \
             patch("app_ui.setup_wizard.download_hand_landmarker_model") as dl_hm, \
             patch("app_ui.setup_wizard.download_vosk_model") as dl_vosk, \
             patch("app_ui.setup_wizard.download_whisper_model") as dl_wh, \
             patch("app_ui.setup_wizard.patch_model_paths") as patch_paths:
            res = run_setup_wizard(cfg, headless=True)

        assert res.completed is True
        assert res.camera_ok is True
        assert res.mic_ok is True
        assert res.models_downloaded is True
        dl_hm.assert_called_once()
        dl_vosk.assert_called_once()
        dl_wh.assert_called_once()
        patch_paths.assert_called_once()
        assert Path(tmp_path / "VirtualMouse" / "setup_complete.json").exists()
