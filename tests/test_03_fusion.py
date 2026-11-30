"""Unit tests for Phase 3 Fusion Layer (M9)."""

from __future__ import annotations

import time
import numpy as np
import pytest

from audio.intent_parser import CommandAction, CommandIntent
from audio.mode_controller import AudioMode
from fusion.engine import (
    FusedIntent,
    FusionEngine,
    IntentSource,
    IntentType,
)
from vision.activation_control import ControlAction
from vision.gesture_classifier import GestureType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ctrl(
    active: bool = True,
    gesture: GestureType = GestureType.MOVE,
    screen_xy=None,
    trigger_left: bool = False,
    trigger_right: bool = False,
    dragging: bool = False,
    state_changed: bool = False,
) -> ControlAction:
    return ControlAction(
        active=active,
        gesture=gesture,
        screen_xy=screen_xy or (500, 400),
        trigger_left_click=trigger_left,
        trigger_right_click=trigger_right,
        dragging=dragging,
        state_changed=state_changed,
    )


def _audio(action: CommandAction, raw: str = "", args: dict = None) -> CommandIntent:
    return CommandIntent(
        action=action,
        raw_text=raw or action.value,
        confidence=0.92,
        args=args or {},
    )


# ---------------------------------------------------------------------------
# Vision → FusedIntent
# ---------------------------------------------------------------------------

class TestVisionFusion:

    def test_cursor_move_produces_cursor_move_intent(self):
        engine = FusionEngine()
        fi = engine.process_vision(_ctrl(gesture=GestureType.MOVE, screen_xy=(300, 200)))
        assert fi.intent_type == IntentType.CURSOR_MOVE
        assert fi.source == IntentSource.VISION
        assert fi.screen_xy == (300, 200)

    def test_left_click_produces_left_click_intent(self):
        engine = FusionEngine()
        fi = engine.process_vision(_ctrl(gesture=GestureType.LEFT_CLICK, trigger_left=True))
        assert fi.intent_type == IntentType.LEFT_CLICK

    def test_right_click_produces_right_click_intent(self):
        engine = FusionEngine()
        fi = engine.process_vision(_ctrl(gesture=GestureType.RIGHT_CLICK, trigger_right=True))
        assert fi.intent_type == IntentType.RIGHT_CLICK

    def test_drag_start(self):
        engine = FusionEngine()
        fi = engine.process_vision(_ctrl(gesture=GestureType.DRAG, dragging=True))
        assert fi.intent_type == IntentType.DRAG_START

    def test_drag_move_on_subsequent_drag_frame(self):
        engine = FusionEngine()
        engine.process_vision(_ctrl(gesture=GestureType.DRAG, dragging=True))  # start
        fi = engine.process_vision(_ctrl(gesture=GestureType.DRAG, dragging=True))  # move
        assert fi.intent_type == IntentType.DRAG_MOVE

    def test_drag_end_when_drag_stops(self):
        engine = FusionEngine()
        engine.process_vision(_ctrl(gesture=GestureType.DRAG, dragging=True))  # start
        fi = engine.process_vision(_ctrl(gesture=GestureType.MOVE, dragging=False))  # release
        assert fi.intent_type == IntentType.DRAG_END

    def test_activation_on_intent(self):
        engine = FusionEngine()
        fi = engine.process_vision(_ctrl(active=True, state_changed=True))
        assert fi.intent_type == IntentType.ACTIVATION_ON
        assert fi.source == IntentSource.SYSTEM

    def test_activation_off_intent(self):
        engine = FusionEngine()
        fi = engine.process_vision(_ctrl(active=False, state_changed=True))
        assert fi.intent_type == IntentType.ACTIVATION_OFF

    def test_inactive_vision_produces_none_intent(self):
        engine = FusionEngine()
        fi = engine.process_vision(_ctrl(active=False, state_changed=False))
        assert fi.intent_type == IntentType.NONE


# ---------------------------------------------------------------------------
# Audio → FusedIntent
# ---------------------------------------------------------------------------

class TestAudioFusion:

    def test_scroll_up_command(self):
        engine = FusionEngine()
        fi = engine.process_audio_command(_audio(CommandAction.SCROLL_UP, "scroll up"))
        assert fi.intent_type == IntentType.SCROLL_UP
        assert fi.source == IntentSource.AUDIO

    def test_scroll_down_command(self):
        engine = FusionEngine()
        fi = engine.process_audio_command(_audio(CommandAction.SCROLL_DOWN))
        assert fi.intent_type == IntentType.SCROLL_DOWN

    def test_close_window_command(self):
        engine = FusionEngine()
        fi = engine.process_audio_command(_audio(CommandAction.CLOSE_WINDOW, args={"target": "window"}))
        assert fi.intent_type == IntentType.CLOSE_WINDOW
        assert fi.command_args.get("target") == "window"

    def test_screenshot_command(self):
        engine = FusionEngine()
        fi = engine.process_audio_command(_audio(CommandAction.SCREENSHOT))
        assert fi.intent_type == IntentType.SCREENSHOT

    def test_undo_command(self):
        engine = FusionEngine()
        fi = engine.process_audio_command(_audio(CommandAction.UNDO))
        assert fi.intent_type == IntentType.UNDO

    def test_unknown_audio_produces_none(self):
        engine = FusionEngine()
        fi = engine.process_audio_command(_audio(CommandAction.UNKNOWN, "hello"))
        assert fi.intent_type == IntentType.NONE

    def test_dictation_produces_text_insert(self):
        engine = FusionEngine()
        fi = engine.process_dictation("hello world", confidence=0.88)
        assert fi.intent_type == IntentType.TEXT_INSERT
        assert fi.text == "hello world"
        assert fi.source == IntentSource.AUDIO

    def test_all_command_actions_map_to_intent(self):
        """Every CommandAction (except UNKNOWN) must map to a non-NONE IntentType."""
        engine = FusionEngine()
        for action in CommandAction:
            if action == CommandAction.UNKNOWN:
                continue
            fi = engine.process_audio_command(_audio(action))
            assert fi.intent_type != IntentType.NONE, f"{action} mapped to NONE"


# ---------------------------------------------------------------------------
# Priority / Suppression
# ---------------------------------------------------------------------------

class TestFusionPriority:

    def test_gesture_click_suppressed_during_audio_window(self):
        """Gesture clicks within 200 ms of an audio command must be dropped."""
        engine = FusionEngine()
        now = 10.0
        # Fire an audio command
        engine.process_audio_command(_audio(CommandAction.SCROLL_UP), now=now)
        # Immediately fire a gesture left-click (within suppression window)
        fi = engine.process_vision(
            _ctrl(trigger_left=True, gesture=GestureType.LEFT_CLICK),
            now=now + 0.05,
        )
        assert fi.intent_type == IntentType.NONE

    def test_gesture_click_allowed_after_suppression_window(self):
        """Gesture clicks after the suppression window must pass through."""
        engine = FusionEngine()
        now = 10.0
        engine.process_audio_command(_audio(CommandAction.SCROLL_UP), now=now)
        fi = engine.process_vision(
            _ctrl(trigger_left=True, gesture=GestureType.LEFT_CLICK),
            now=now + 0.30,
        )
        assert fi.intent_type == IntentType.LEFT_CLICK

    def test_cursor_move_not_suppressed_by_audio(self):
        """Cursor movement must NEVER be suppressed by audio commands."""
        engine = FusionEngine()
        now = 10.0
        engine.process_audio_command(_audio(CommandAction.SCROLL_UP), now=now)
        fi = engine.process_vision(
            _ctrl(gesture=GestureType.MOVE, screen_xy=(100, 100)),
            now=now + 0.01,
        )
        assert fi.intent_type == IntentType.CURSOR_MOVE

    def test_right_click_suppressed_during_audio_window(self):
        engine = FusionEngine()
        now = 5.0
        engine.process_audio_command(_audio(CommandAction.COPY), now=now)
        fi = engine.process_vision(
            _ctrl(trigger_right=True, gesture=GestureType.RIGHT_CLICK),
            now=now + 0.10,
        )
        assert fi.intent_type == IntentType.NONE


# ---------------------------------------------------------------------------
# Mode & System intents
# ---------------------------------------------------------------------------

class TestModeAndSystem:

    def test_mode_change_produces_system_intent(self):
        engine = FusionEngine()
        fi = engine.set_audio_mode(AudioMode.COMMAND)
        assert fi.intent_type == IntentType.MODE_CHANGE
        assert fi.source == IntentSource.SYSTEM
        assert fi.command_args["mode"] == "command"

    def test_audio_mode_tracked(self):
        engine = FusionEngine()
        engine.set_audio_mode(AudioMode.DICTATION)
        assert engine.audio_mode == AudioMode.DICTATION

    def test_reset_clears_suppression_state(self):
        engine = FusionEngine()
        now = 10.0
        engine.process_audio_command(_audio(CommandAction.COPY), now=now)
        engine.reset()
        # After reset, clicks should pass through immediately
        fi = engine.process_vision(
            _ctrl(trigger_left=True, gesture=GestureType.LEFT_CLICK),
            now=now + 0.01,
        )
        assert fi.intent_type == IntentType.LEFT_CLICK

    def test_reset_clears_drag_state(self):
        engine = FusionEngine()
        engine.process_vision(_ctrl(gesture=GestureType.DRAG, dragging=True))
        engine.reset()
        # Next drag frame should be DRAG_START again (not DRAG_MOVE)
        fi = engine.process_vision(_ctrl(gesture=GestureType.DRAG, dragging=True))
        assert fi.intent_type == IntentType.DRAG_START


# ---------------------------------------------------------------------------
# FusedIntent dataclass
# ---------------------------------------------------------------------------

class TestFusedIntent:

    def test_defaults(self):
        fi = FusedIntent(intent_type=IntentType.CURSOR_MOVE, source=IntentSource.VISION)
        assert fi.screen_xy is None
        assert fi.text is None
        assert fi.confidence == 1.0

    def test_timestamp_auto_set(self):
        before = time.monotonic()
        fi = FusedIntent(intent_type=IntentType.NONE, source=IntentSource.SYSTEM)
        after = time.monotonic()
        assert before <= fi.timestamp <= after

    def test_command_args_independent(self):
        fi1 = FusedIntent(intent_type=IntentType.CLOSE_WINDOW, source=IntentSource.AUDIO,
                          command_args={"target": "tab"})
        fi2 = FusedIntent(intent_type=IntentType.CLOSE_WINDOW, source=IntentSource.AUDIO)
        assert fi1.command_args != fi2.command_args
