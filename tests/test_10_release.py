"""Unit and security pass tests for Phase 11: Auto-start, Update Check, and Hardening."""

from __future__ import annotations

import io
import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app_control.app_profiles import EXPLORER_PROFILE, AppProfileRegistry
from app_control.confirmation_gate import ConfirmationGate, GateState
from app_control.executor import OSActionExecutor
from fusion.coordinator import SystemConfig, ThreadCoordinator
from fusion.engine import FusedIntent, IntentSource, IntentType
from utils.autostart import get_default_launch_command, is_autostart_enabled, set_autostart
from utils.config import load_config
from utils.updater import check_for_updates, is_newer_version, parse_semver


class TestAutoStart:

    def test_autostart_disabled_by_default_in_config(self):
        cfg = load_config()
        assert cfg["deployment"]["autostart_on_login"] is False

    def test_default_launch_command_contains_tray_flag(self):
        cmd = get_default_launch_command()
        assert "--tray" in cmd

    def test_set_and_check_autostart_uses_hkcu_run(self):
        fake_key = MagicMock()
        fake_winreg = MagicMock()
        fake_winreg.HKEY_CURRENT_USER = 1
        fake_winreg.KEY_READ = 2
        fake_winreg.KEY_SET_VALUE = 3
        fake_winreg.OpenKey.return_value.__enter__.return_value = fake_key

        with patch.dict("sys.modules", {"winreg": fake_winreg}):
            assert set_autostart(True, command='"python.exe" "main.py" --tray') is True
            fake_winreg.SetValueEx.assert_called_once()
            assert is_autostart_enabled() is True
            assert set_autostart(False) is True
            fake_winreg.DeleteValue.assert_called_once()


class TestUpdateChecker:

    def test_semver_comparison(self):
        assert parse_semver("v1.2.3") == (1, 2, 3)
        assert is_newer_version("v1.1.0", "1.0.0") is True
        assert is_newer_version("v1.0.0", "1.0.0") is False
        assert is_newer_version("v0.9.0", "1.0.0") is False

    def test_check_for_updates_detects_newer_github_release(self):
        payload = json.dumps({
            "tag_name": "v1.2.0",
            "html_url": "https://github.com/example/VIRTUAL-MOUSE/releases/tag/v1.2.0",
        }).encode("utf-8")
        fake_resp = MagicMock()
        fake_resp.__enter__.return_value = io.BytesIO(payload)

        with patch("utils.updater.urllib.request.urlopen", return_value=fake_resp):
            info = check_for_updates(github_repo="example/VIRTUAL-MOUSE", current_version="1.0.0")

        assert info.update_available is True
        assert info.latest_version == "1.2.0"
        assert "v1.2.0" in info.release_url

    def test_check_for_updates_offline_returns_safe_default(self):
        with patch("utils.updater.urllib.request.urlopen", side_effect=OSError("offline")):
            info = check_for_updates(github_repo="example/VIRTUAL-MOUSE", current_version="1.0.0")
        assert info.update_available is False


class TestSecurityPass:

    def test_no_hardcoded_api_keys_or_secrets(self):
        root = Path(__file__).parent.parent
        secret_pattern = re.compile(
            r"(api[_-]?key|secret[_-]?key|password|token)\s*=\s*['\"][A-Za-z0-9_\-]{12,}['\"]",
            re.IGNORECASE,
        )
        hits = []
        for py_file in root.rglob("*.py"):
            if any(p in py_file.parts for p in (".venv", "tests", ".pytest_cache", "dist", "build")):
                continue
            text = py_file.read_text(encoding="utf-8")
            if secret_pattern.search(text):
                hits.append(str(py_file))
        assert hits == []

    def test_camera_and_mic_inactive_until_coordinator_started(self):
        cfg = SystemConfig(enable_evaluation=False)
        with patch("fusion.coordinator.VideoCaptureModule") as mock_cap, \
             patch("fusion.coordinator.VADPipeline") as mock_vad:
            coord = ThreadCoordinator(cfg)
            mock_cap.return_value.start.assert_not_called()
            mock_vad.return_value.start.assert_not_called()
            assert coord.vision_active is False
            assert coord.audio_active is False

    def test_confirmation_gate_cannot_be_bypassed_by_malformed_inputs(self):
        stub = MagicMock()
        reg = MagicMock(spec=AppProfileRegistry)
        reg.get_active_profile.return_value = EXPLORER_PROFILE
        gate = ConfirmationGate(executor=stub, registry=reg, always_confirm=[])

        # 1. Empty always_confirm override cannot disable close_window protection
        state = gate.handle(FusedIntent(intent_type=IntentType.CLOSE_WINDOW, source=IntentSource.AUDIO))
        assert state == GateState.PENDING
        stub.execute.assert_not_called()
        gate.cancel()

        # 2. Malformed intent_type (raw string instead of IntentType) is blocked
        malformed = SimpleNamespace(intent_type="close_window", command_args={})
        gate.handle(malformed)  # type: ignore[arg-type]
        stub.execute.assert_not_called()

        # 3. Profile-protected command_args action ("delete") cannot bypass gate
        arg_attack = FusedIntent(
            intent_type=IntentType.NONE,
            source=IntentSource.AUDIO,
            command_args={"action": "delete"},
        )
        assert gate.handle(arg_attack) == GateState.PENDING
        stub.execute.assert_not_called()

        # 4. Mixed "no yes" voice transcript fails safe (cancel wins)
        assert gate.process_voice_input("no yes") is True
        assert gate.state == GateState.IDLE
        stub.execute.assert_not_called()

    def test_clipboard_paste_uses_stdin_without_shell_interpolation(self):
        payload = 'hello "$(calc)" `whoami` "quoted"'
        with patch.object(OSActionExecutor, "_set_windows_clipboard", return_value=False), \
             patch("app_control.executor.subprocess.run") as mock_run, \
             patch("app_control.executor.pyautogui.hotkey"):
            OSActionExecutor._clipboard_paste(payload)

        mock_run.assert_called_once()
        cmd = mock_run.call_args.args[0]
        assert "$input | Set-Clipboard" in cmd
        assert payload not in " ".join(cmd)
        assert mock_run.call_args.kwargs["input"] == payload
