"""M9: Command Fusion Layer.

Merges the continuous vision stream (gestures → ControlAction) and the
discrete audio stream (CommandIntent / DictationResult) into a single
FusedIntent stream for the App Control layer.

Priority & Disambiguation Rules
--------------------------------
1. AUDIO COMMAND > GESTURE for the same logical action — speech is deliberate.
2. CURSOR MOVEMENT (gesture MOVE/DRAG) always passes through — it has no audio
   equivalent and must stay low-latency.
3. GESTURE CLICK/RIGHT-CLICK is suppressed for the duration of an audio
   command window (200 ms) to avoid accidental double-actions.
4. DICTATION text is routed as a TEXT_INSERT intent; gestures continue normally.
5. If both vision and audio fire conflicting discrete actions within the
   fusion window, the audio action wins and the gesture is discarded.
6. MODE changes (IDLE/COMMAND/DICTATION) flow through as SYSTEM intents.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Tuple

from audio.intent_parser import CommandAction, CommandIntent
from audio.mode_controller import AudioMode
from utils.logger import get_logger
from vision.activation_control import ControlAction
from vision.gesture_classifier import GestureType

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Unified intent schema
# ---------------------------------------------------------------------------

class IntentSource(str, Enum):
    VISION  = "vision"
    AUDIO   = "audio"
    FUSION  = "fusion"   # synthesised from both
    SYSTEM  = "system"   # mode changes, activation events


class IntentType(str, Enum):
    # Cursor
    CURSOR_MOVE       = "cursor_move"
    LEFT_CLICK        = "left_click"
    RIGHT_CLICK       = "right_click"
    DRAG_START        = "drag_start"
    DRAG_MOVE         = "drag_move"
    DRAG_END          = "drag_end"
    # Scroll
    SCROLL_UP         = "scroll_up"
    SCROLL_DOWN       = "scroll_down"
    SCROLL_LEFT       = "scroll_left"
    SCROLL_RIGHT      = "scroll_right"
    # Window / app
    CLOSE_WINDOW      = "close_window"
    MINIMIZE          = "minimize"
    MAXIMIZE          = "maximize"
    SWITCH_TAB        = "switch_tab"
    NEW_TAB           = "new_tab"
    SCREENSHOT        = "screenshot"
    # Edit
    UNDO              = "undo"
    REDO              = "redo"
    COPY              = "copy"
    PASTE             = "paste"
    CUT               = "cut"
    SELECT_ALL        = "select_all"
    SEND              = "send"
    DELETE            = "delete"
    # Media / system
    VOLUME_UP         = "volume_up"
    VOLUME_DOWN       = "volume_down"
    MUTE              = "mute"
    PLAY_PAUSE        = "play_pause"
    # Text / dictation
    TEXT_INSERT       = "text_insert"
    # System
    ACTIVATION_ON     = "activation_on"
    ACTIVATION_OFF    = "activation_off"
    MODE_CHANGE       = "mode_change"
    OPEN_APP          = "open_app"
    NONE              = "none"


# Map CommandAction → IntentType (1-to-1 where possible)
_COMMAND_ACTION_TO_INTENT: Dict[CommandAction, IntentType] = {
    CommandAction.SCROLL_UP:    IntentType.SCROLL_UP,
    CommandAction.SCROLL_DOWN:  IntentType.SCROLL_DOWN,
    CommandAction.SCROLL_LEFT:  IntentType.SCROLL_LEFT,
    CommandAction.SCROLL_RIGHT: IntentType.SCROLL_RIGHT,
    CommandAction.CLOSE_WINDOW: IntentType.CLOSE_WINDOW,
    CommandAction.MINIMIZE:     IntentType.MINIMIZE,
    CommandAction.MAXIMIZE:     IntentType.MAXIMIZE,
    CommandAction.SWITCH_TAB:   IntentType.SWITCH_TAB,
    CommandAction.NEW_TAB:      IntentType.NEW_TAB,
    CommandAction.SCREENSHOT:   IntentType.SCREENSHOT,
    CommandAction.UNDO:         IntentType.UNDO,
    CommandAction.REDO:         IntentType.REDO,
    CommandAction.COPY:         IntentType.COPY,
    CommandAction.PASTE:        IntentType.PASTE,
    CommandAction.CUT:          IntentType.CUT,
    CommandAction.SELECT_ALL:   IntentType.SELECT_ALL,
    CommandAction.SEND:         IntentType.SEND,
    CommandAction.DELETE:       IntentType.DELETE,
    CommandAction.VOLUME_UP:    IntentType.VOLUME_UP,
    CommandAction.VOLUME_DOWN:  IntentType.VOLUME_DOWN,
    CommandAction.MUTE:         IntentType.MUTE,
    CommandAction.PLAY_PAUSE:   IntentType.PLAY_PAUSE,
    CommandAction.OPEN_APP:     IntentType.OPEN_APP,
    CommandAction.SWITCH_MODE:  IntentType.MODE_CHANGE,
}


@dataclass
class FusedIntent:
    """Unified command emitted by the FusionEngine for the App Control layer."""

    intent_type: IntentType
    source: IntentSource
    timestamp: float = field(default_factory=time.monotonic)

    # Cursor / spatial payload
    screen_xy: Optional[Tuple[int, int]] = None

    # Audio payload
    command_args: Dict[str, Any] = field(default_factory=dict)
    text: Optional[str] = None           # for TEXT_INSERT
    raw_transcript: Optional[str] = None

    # Metadata
    confidence: float = 1.0
    gesture: Optional[GestureType] = None
    audio_action: Optional[CommandAction] = None


# ---------------------------------------------------------------------------
# FusionEngine
# ---------------------------------------------------------------------------

class FusionEngine:
    """Merges vision ControlAction and audio CommandIntent into FusedIntent.

    Designed to be called from a single coordination loop:

        while True:
            ctrl   = activation_controller.process(classifier.predict(...))
            intent = fusion.process_vision(ctrl)
            if audio_intent := intent_parser.parse_text("scroll down"):
                intent = fusion.process_audio(audio_intent)
            # pass intent to app_control

    Thread-safe: audio events may arrive from a background VAD/Vosk thread.
    """

    # How long after an audio command to suppress conflicting gesture clicks
    AUDIO_COMMAND_SUPPRESSION_SEC: float = 0.20

    def __init__(self, suppression_sec: Optional[float] = None) -> None:
        self.suppression_sec = (
            self.AUDIO_COMMAND_SUPPRESSION_SEC if suppression_sec is None else suppression_sec
        )
        self._lock = threading.Lock()
        self._last_audio_command_time: Optional[float] = None
        self._last_audio_intent_type: Optional[IntentType] = None
        self._was_dragging: bool = False
        self._audio_mode: AudioMode = AudioMode.IDLE

    # ------------------------------------------------------------------
    # Vision input
    # ------------------------------------------------------------------

    def process_vision(
        self, action: ControlAction, now: Optional[float] = None
    ) -> FusedIntent:
        """Convert a ControlAction from the vision pipeline into a FusedIntent."""
        t = now if now is not None else time.monotonic()

        # Activation state changes
        if action.state_changed:
            if action.active:
                return FusedIntent(
                    intent_type=IntentType.ACTIVATION_ON,
                    source=IntentSource.SYSTEM,
                    timestamp=t,
                )
            else:
                self._was_dragging = False
                return FusedIntent(
                    intent_type=IntentType.ACTIVATION_OFF,
                    source=IntentSource.SYSTEM,
                    timestamp=t,
                )

        if not action.active:
            return FusedIntent(intent_type=IntentType.NONE, source=IntentSource.SYSTEM, timestamp=t)

        with self._lock:
            in_suppression = (
                self._last_audio_command_time is not None
                and (t - self._last_audio_command_time) < self.suppression_sec
            )

        # --- Drag lifecycle ---
        if action.dragging:
            if not self._was_dragging:
                self._was_dragging = True
                return FusedIntent(
                    intent_type=IntentType.DRAG_START,
                    source=IntentSource.VISION,
                    screen_xy=action.screen_xy,
                    gesture=action.gesture,
                    timestamp=t,
                )
            return FusedIntent(
                intent_type=IntentType.DRAG_MOVE,
                source=IntentSource.VISION,
                screen_xy=action.screen_xy,
                gesture=action.gesture,
                timestamp=t,
            )
        elif self._was_dragging:
            self._was_dragging = False
            return FusedIntent(
                intent_type=IntentType.DRAG_END,
                source=IntentSource.VISION,
                screen_xy=action.screen_xy,
                gesture=action.gesture,
                timestamp=t,
            )

        # --- Cursor move ---
        if action.gesture == GestureType.MOVE and action.screen_xy:
            return FusedIntent(
                intent_type=IntentType.CURSOR_MOVE,
                source=IntentSource.VISION,
                screen_xy=action.screen_xy,
                gesture=action.gesture,
                confidence=1.0,
                timestamp=t,
            )

        # --- Clicks (suppressed during audio command window) ---
        if action.trigger_left_click and not in_suppression:
            return FusedIntent(
                intent_type=IntentType.LEFT_CLICK,
                source=IntentSource.VISION,
                screen_xy=action.screen_xy,
                gesture=action.gesture,
                confidence=0.95,
                timestamp=t,
            )

        if action.trigger_right_click and not in_suppression:
            return FusedIntent(
                intent_type=IntentType.RIGHT_CLICK,
                source=IntentSource.VISION,
                screen_xy=action.screen_xy,
                gesture=action.gesture,
                confidence=0.91,
                timestamp=t,
            )

        # --- One-handed scroll & volume gestures ---
        if not in_suppression:
            for flag, itype in (
                (action.trigger_scroll_up, IntentType.SCROLL_UP),
                (action.trigger_scroll_down, IntentType.SCROLL_DOWN),
                (action.trigger_volume_up, IntentType.VOLUME_UP),
                (action.trigger_volume_down, IntentType.VOLUME_DOWN),
            ):
                if flag:
                    return FusedIntent(
                        intent_type=itype,
                        source=IntentSource.VISION,
                        gesture=action.gesture,
                        confidence=0.90,
                        timestamp=t,
                    )

        return FusedIntent(intent_type=IntentType.NONE, source=IntentSource.VISION, timestamp=t)

    # ------------------------------------------------------------------
    # Audio input — called from background thread or main loop
    # ------------------------------------------------------------------

    def process_audio_command(
        self,
        intent: CommandIntent,
        now: Optional[float] = None,
    ) -> FusedIntent:
        """Convert a CommandIntent from the audio pipeline into a FusedIntent.

        Records the event timestamp to trigger click suppression on the vision side.
        """
        t = now if now is not None else time.monotonic()

        if intent.action == CommandAction.UNKNOWN:
            return FusedIntent(intent_type=IntentType.NONE, source=IntentSource.AUDIO, timestamp=t)

        intent_type = _COMMAND_ACTION_TO_INTENT.get(intent.action, IntentType.NONE)

        with self._lock:
            self._last_audio_command_time = t
            self._last_audio_intent_type = intent_type

        return FusedIntent(
            intent_type=intent_type,
            source=IntentSource.AUDIO,
            command_args=dict(intent.args),
            raw_transcript=intent.raw_text,
            confidence=intent.confidence,
            audio_action=intent.action,
            timestamp=t,
        )

    def process_dictation(
        self,
        text: str,
        confidence: float = 0.9,
        now: Optional[float] = None,
    ) -> FusedIntent:
        """Wrap a dictation transcript into a TEXT_INSERT FusedIntent."""
        t = now if now is not None else time.monotonic()
        return FusedIntent(
            intent_type=IntentType.TEXT_INSERT,
            source=IntentSource.AUDIO,
            text=text,
            raw_transcript=text,
            confidence=confidence,
            timestamp=t,
        )

    def set_audio_mode(self, mode: AudioMode) -> FusedIntent:
        """Update the tracked audio mode and emit a MODE_CHANGE system intent."""
        self._audio_mode = mode
        return FusedIntent(
            intent_type=IntentType.MODE_CHANGE,
            source=IntentSource.SYSTEM,
            command_args={"mode": mode.value},
        )

    @property
    def audio_mode(self) -> AudioMode:
        return self._audio_mode

    def reset(self) -> None:
        """Reset fusion state (e.g., on deactivation)."""
        with self._lock:
            self._last_audio_command_time = None
            self._last_audio_intent_type = None
        self._was_dragging = False
