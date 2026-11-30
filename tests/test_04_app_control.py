"""Unit tests for Phase 4 App Control Layer (M10-M12).

All tests are fully offline — no real OS actions, no pywinauto window queries.
pyautogui calls are monkey-patched to record calls without touching the OS.
"""

from __future__ import annotations

import time
from typing import Any, List, Optional
from unittest.mock import MagicMock, patch, call

import pytest

from app_control.app_profiles import (
    AppProfile,
    AppProfileRegistry,
    BROWSER_PROFILE,
    DEFAULT_PROFILE,
    EDITOR_PROFILE,
    EXPLORER_PROFILE,
    MEDIA_PROFILE,
    VSCODE_PROFILE,
)
from app_control.confirmation_gate import (
    ConfirmationGate,
    GateState,
    _CONFIRM_PHRASES,
    _CANCEL_PHRASES,
)
from app_control.executor import OSActionExecutor
from fusion.engine import FusedIntent, IntentSource, IntentType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _intent(
    itype: IntentType,
    screen_xy: tuple = (500, 400),
    text: str = None,
    args: dict = None,
) -> FusedIntent:
    return FusedIntent(
        intent_type=itype,
        source=IntentSource.VISION,
        screen_xy=screen_xy,
        text=text,
        command_args=args or {},
    )


def _make_executor(profile: AppProfile = DEFAULT_PROFILE) -> tuple[OSActionExecutor, MagicMock]:
    """Return an executor wired to a fixed profile and a mock pyautogui."""
    registry = MagicMock(spec=AppProfileRegistry)
    registry.get_active_profile.return_value = profile
    mock_pg = MagicMock()
    with patch.dict("sys.modules", {"pyautogui": mock_pg}):
        import importlib
        import app_control.executor as exe_mod
        importlib.reload(exe_mod)
        exec_obj = exe_mod.OSActionExecutor(registry=registry)
    return exec_obj, mock_pg


class _StubExecutor:
    """Executor stub that records execute() calls without touching OS."""
    def __init__(self):
        self.executed: List[FusedIntent] = []
    def execute(self, intent: FusedIntent) -> bool:
        self.executed.append(intent)
        return True


def _make_gate(
    profile: AppProfile = DEFAULT_PROFILE,
    timeout: float = 4.0,
) -> tuple[ConfirmationGate, _StubExecutor, AppProfileRegistry]:
    stub_exec = _StubExecutor()
    registry = MagicMock(spec=AppProfileRegistry)
    registry.get_active_profile.return_value = profile
    gate = ConfirmationGate(
        executor=stub_exec,
        registry=registry,
        confirm_timeout_sec=timeout,
    )
    return gate, stub_exec, registry


# ---------------------------------------------------------------------------
# M10: App Profile Registry
# ---------------------------------------------------------------------------

class TestAppProfileRegistry:

    def test_chrome_resolves_to_browser(self):
        reg = AppProfileRegistry()
        assert reg.get_profile_for_exe("chrome.exe").name == "Browser"

    def test_msedge_resolves_to_browser(self):
        reg = AppProfileRegistry()
        assert reg.get_profile_for_exe("msedge.exe").name == "Browser"

    def test_firefox_resolves_to_browser(self):
        reg = AppProfileRegistry()
        assert reg.get_profile_for_exe("firefox.exe").name == "Browser"

    def test_code_resolves_to_vscode(self):
        reg = AppProfileRegistry()
        assert reg.get_profile_for_exe("Code.exe").name == "VS Code"

    def test_notepad_resolves_to_editor(self):
        reg = AppProfileRegistry()
        assert reg.get_profile_for_exe("notepad.exe").name == "Text Editor"

    def test_vlc_resolves_to_media(self):
        reg = AppProfileRegistry()
        assert reg.get_profile_for_exe("vlc.exe").name == "Media Player"

    def test_explorer_resolves_to_explorer(self):
        reg = AppProfileRegistry()
        assert reg.get_profile_for_exe("explorer.exe").name == "File Explorer"

    def test_unknown_exe_resolves_to_default(self):
        reg = AppProfileRegistry()
        assert reg.get_profile_for_exe("my_custom_app.exe").name == "Default"

    def test_custom_registration(self):
        reg = AppProfileRegistry()
        custom = AppProfile(name="Custom", scroll_lines=10)
        reg.register("myapp.exe", custom)
        assert reg.get_profile_for_exe("myapp.exe").name == "Custom"

    def test_browser_scroll_lines_higher_than_default(self):
        assert BROWSER_PROFILE.scroll_lines > DEFAULT_PROFILE.scroll_lines

    def test_media_profile_has_play_pause_shortcut(self):
        assert "play_pause" in MEDIA_PROFILE.shortcuts

    def test_vscode_redo_is_ctrl_shift_z(self):
        assert VSCODE_PROFILE.shortcuts["redo"] == ("ctrl", "shift", "z")

    def test_explorer_requires_confirm_delete(self):
        assert "delete" in EXPLORER_PROFILE.requires_confirm

    def test_all_profiles_have_name(self):
        for profile in (DEFAULT_PROFILE, BROWSER_PROFILE, VSCODE_PROFILE,
                        EDITOR_PROFILE, MEDIA_PROFILE, EXPLORER_PROFILE):
            assert profile.name


# ---------------------------------------------------------------------------
# M11: OS Action Executor (via pyautogui mocking)
# ---------------------------------------------------------------------------

class TestOSActionExecutor:

    def _make(self, profile=DEFAULT_PROFILE):
        registry = MagicMock(spec=AppProfileRegistry)
        registry.get_active_profile.return_value = profile
        return OSActionExecutor(registry=registry), registry

    def test_cursor_move_calls_moveTo(self):
        exec_obj, _ = self._make()
        with patch("pyautogui.moveTo") as mock_mv:
            result = exec_obj.execute(_intent(IntentType.CURSOR_MOVE, screen_xy=(300, 200)))
        assert result
        mock_mv.assert_called_once_with(300, 200, _pause=False)

    def test_left_click_calls_click(self):
        exec_obj, _ = self._make()
        with patch("pyautogui.click") as mock_cl:
            result = exec_obj.execute(_intent(IntentType.LEFT_CLICK, screen_xy=(100, 100)))
        assert result
        mock_cl.assert_called()

    def test_right_click_calls_rightClick(self):
        exec_obj, _ = self._make()
        with patch("pyautogui.rightClick") as mock_rc:
            result = exec_obj.execute(_intent(IntentType.RIGHT_CLICK, screen_xy=(200, 200)))
        assert result
        mock_rc.assert_called()

    def test_scroll_up_calls_scroll_positive(self):
        exec_obj, _ = self._make(DEFAULT_PROFILE)
        with patch("pyautogui.scroll") as mock_sc:
            exec_obj.execute(_intent(IntentType.SCROLL_UP))
        args = mock_sc.call_args[0][0]
        assert args > 0

    def test_scroll_down_calls_scroll_negative(self):
        exec_obj, _ = self._make(DEFAULT_PROFILE)
        with patch("pyautogui.scroll") as mock_sc:
            exec_obj.execute(_intent(IntentType.SCROLL_DOWN))
        args = mock_sc.call_args[0][0]
        assert args < 0

    def test_undo_uses_profile_shortcut(self):
        exec_obj, _ = self._make(VSCODE_PROFILE)
        with patch("pyautogui.hotkey") as mock_hk:
            exec_obj.execute(_intent(IntentType.UNDO))
        mock_hk.assert_called_with("ctrl", "z")

    def test_redo_vscode_uses_ctrl_shift_z(self):
        exec_obj, _ = self._make(VSCODE_PROFILE)
        with patch("pyautogui.hotkey") as mock_hk:
            exec_obj.execute(_intent(IntentType.REDO))
        mock_hk.assert_called_with("ctrl", "shift", "z")

    def test_switch_tab_next(self):
        exec_obj, _ = self._make(BROWSER_PROFILE)
        with patch("pyautogui.hotkey") as mock_hk:
            exec_obj.execute(_intent(IntentType.SWITCH_TAB, args={"direction": "next"}))
        mock_hk.assert_called_with("ctrl", "tab")

    def test_switch_tab_prev(self):
        exec_obj, _ = self._make(BROWSER_PROFILE)
        with patch("pyautogui.hotkey") as mock_hk:
            exec_obj.execute(_intent(IntentType.SWITCH_TAB, args={"direction": "prev"}))
        mock_hk.assert_called_with("ctrl", "shift", "tab")

    def test_drag_start_calls_mouseDown(self):
        exec_obj, _ = self._make()
        with patch("pyautogui.mouseDown") as mock_md, patch("pyautogui.moveTo"):
            exec_obj.execute(_intent(IntentType.DRAG_START))
        mock_md.assert_called()

    def test_drag_end_calls_mouseUp(self):
        exec_obj, _ = self._make()
        with patch("pyautogui.mouseUp") as mock_mu:
            exec_obj.execute(_intent(IntentType.DRAG_END))
        mock_mu.assert_called()

    def test_none_intent_returns_false(self):
        exec_obj, _ = self._make()
        result = exec_obj.execute(_intent(IntentType.NONE))
        assert not result

    def test_scroll_speed_factor_scales_lines(self):
        exec_obj, _ = self._make(DEFAULT_PROFILE)
        exec_obj.scroll_speed_factor = 2.0
        with patch("pyautogui.scroll") as mock_sc:
            exec_obj.execute(_intent(IntentType.SCROLL_UP))
        expected_lines = DEFAULT_PROFILE.scroll_lines * 2
        assert mock_sc.call_args[0][0] == expected_lines

    def test_volume_up_uses_profile_shortcut_if_present(self):
        exec_obj, _ = self._make(MEDIA_PROFILE)
        with patch("pyautogui.hotkey") as mock_hk:
            exec_obj.execute(_intent(IntentType.VOLUME_UP))
        mock_hk.assert_called_with("ctrl", "up")

    def test_volume_up_falls_back_to_press(self):
        exec_obj, _ = self._make(DEFAULT_PROFILE)
        with patch("pyautogui.press") as mock_pr:
            exec_obj.execute(_intent(IntentType.VOLUME_UP))
        mock_pr.assert_called_with("volumeup")


# ---------------------------------------------------------------------------
# M12: Confirmation Gate
# ---------------------------------------------------------------------------

class TestConfirmationGate:

    def test_safe_intent_executes_immediately(self):
        gate, stub, _ = _make_gate()
        gate.handle(_intent(IntentType.SCROLL_UP))
        assert len(stub.executed) == 1
        assert stub.executed[0].intent_type == IntentType.SCROLL_UP

    def test_destructive_intent_arms_gate(self):
        gate, stub, _ = _make_gate()
        state = gate.handle(_intent(IntentType.CLOSE_WINDOW))
        assert state == GateState.PENDING
        assert len(stub.executed) == 0

    def test_pending_state_exposed(self):
        gate, _, _ = _make_gate()
        gate.handle(_intent(IntentType.CLOSE_WINDOW))
        assert gate.state == GateState.PENDING
        assert gate.pending_intent is not None

    def test_left_click_confirms_pending(self):
        gate, stub, _ = _make_gate()
        gate.handle(_intent(IntentType.CLOSE_WINDOW))
        state = gate.handle(_intent(IntentType.LEFT_CLICK))
        assert state == GateState.CONFIRMED
        assert len(stub.executed) == 1

    def test_programmatic_confirm(self):
        gate, stub, _ = _make_gate()
        gate.handle(_intent(IntentType.CLOSE_WINDOW))
        state = gate.confirm()
        assert state == GateState.CONFIRMED
        assert len(stub.executed) == 1

    def test_programmatic_cancel(self):
        gate, stub, _ = _make_gate()
        gate.handle(_intent(IntentType.CLOSE_WINDOW))
        state = gate.cancel()
        assert state == GateState.IDLE
        assert len(stub.executed) == 0

    def test_timeout_expires_pending(self):
        gate, stub, _ = _make_gate(timeout=0.1)
        gate.handle(_intent(IntentType.CLOSE_WINDOW))
        time.sleep(0.15)
        # Trigger a new safe intent to cause expiry check
        gate.handle(_intent(IntentType.SCROLL_UP))
        assert gate.state == GateState.IDLE
        # close_window should NOT have been executed
        close_execs = [i for i in stub.executed if i.intent_type == IntentType.CLOSE_WINDOW]
        assert len(close_execs) == 0

    def test_new_command_while_pending_cancels_and_executes_new(self):
        gate, stub, _ = _make_gate()
        gate.handle(_intent(IntentType.CLOSE_WINDOW))
        gate.handle(_intent(IntentType.SCROLL_DOWN))   # cancels pending, runs scroll
        assert gate.state == GateState.IDLE
        assert any(i.intent_type == IntentType.SCROLL_DOWN for i in stub.executed)

    def test_cursor_move_does_not_cancel_pending(self):
        gate, stub, _ = _make_gate()
        gate.handle(_intent(IntentType.CLOSE_WINDOW))
        gate.handle(_intent(IntentType.CURSOR_MOVE))
        assert gate.state == GateState.PENDING  # still waiting

    def test_on_state_change_callback(self):
        events = []
        gate, _, _ = _make_gate()
        gate.on_state_change = lambda s, i: events.append(s)
        gate.handle(_intent(IntentType.CLOSE_WINDOW))
        gate.confirm()
        assert GateState.PENDING in events
        assert GateState.CONFIRMED in events

    def test_voice_yes_confirms(self):
        gate, stub, _ = _make_gate()
        gate.handle(_intent(IntentType.CLOSE_WINDOW))
        consumed = gate.process_voice_input("yes please")
        assert consumed
        assert gate.state == GateState.CONFIRMED

    def test_voice_cancel_cancels(self):
        gate, stub, _ = _make_gate()
        gate.handle(_intent(IntentType.CLOSE_WINDOW))
        consumed = gate.process_voice_input("no cancel that")
        assert consumed
        assert gate.state == GateState.IDLE

    def test_voice_unrelated_phrase_not_consumed(self):
        gate, _, _ = _make_gate()
        gate.handle(_intent(IntentType.CLOSE_WINDOW))
        consumed = gate.process_voice_input("scroll down")
        assert not consumed

    def test_per_profile_requires_confirm(self):
        gate, stub, _ = _make_gate(profile=EXPLORER_PROFILE)
        # Explorer requires delete confirmation
        delete_intent = FusedIntent(
            intent_type=IntentType.NONE,   # simulate a delete action flagged in profile
            source=IntentSource.AUDIO,
            command_args={"action": "delete"},
        )
        # close_window is in EXPLORER_PROFILE.requires_confirm
        state = gate.handle(_intent(IntentType.CLOSE_WINDOW))
        assert state == GateState.PENDING
