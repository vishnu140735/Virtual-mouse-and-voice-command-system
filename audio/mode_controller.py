"""M6: Audio Mode Controller.

Manages switching between three mutually exclusive audio modes:
  - IDLE       : audio captured but not processed
  - COMMAND    : short Vosk command recognition
  - DICTATION  : longer faster-whisper transcription

Mode switches are triggered by:
  1. Explicit gesture from the vision fusion layer
  2. Voice trigger words ("command mode", "type mode", "stop listening")
  3. Automatic timeout fallback
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Callable, Dict, List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


class AudioMode(str, Enum):
    IDLE = "idle"
    COMMAND = "command"
    DICTATION = "dictation"


# Voice trigger words for each mode (lowercase, stripped)
_TRIGGERS: dict[AudioMode, list[str]] = {
    AudioMode.COMMAND:   ["command mode", "command", "hey mouse"],
    AudioMode.DICTATION: ["type mode", "dictation mode", "dictation", "start typing", "type"],
    AudioMode.IDLE:      ["stop listening", "sleep", "pause mouse", "idle"],
}


class ModeController:
    """Thread-safe audio mode controller with timeout auto-fallback.

    Args:
        default_mode: Mode to fall back to after command_timeout_sec.
        command_timeout_sec: Seconds of silence before reverting from COMMAND.
        dictation_timeout_sec: Seconds of silence before reverting from DICTATION.
        on_mode_change: Optional callback invoked when mode changes.
    """

    def __init__(
        self,
        default_mode: AudioMode = AudioMode.IDLE,
        command_timeout_sec: float = 8.0,
        dictation_timeout_sec: float = 20.0,
        on_mode_change: Optional[Callable[[AudioMode, AudioMode], None]] = None,
        triggers: Optional[Dict[AudioMode, List[str]]] = None,
    ) -> None:
        self._mode = default_mode
        self._default_mode = default_mode
        self._command_timeout = command_timeout_sec
        self._dictation_timeout = dictation_timeout_sec
        self.on_mode_change = on_mode_change
        self._triggers = triggers or _TRIGGERS
        self._last_activity: float = time.monotonic()

    @property
    def mode(self) -> AudioMode:
        return self._mode

    def set_mode(self, new_mode: AudioMode, reason: str = "explicit") -> bool:
        """Set mode directly (e.g., triggered by gesture). Returns True if changed."""
        if new_mode == self._mode:
            return False
        old = self._mode
        self._mode = new_mode
        self._last_activity = time.monotonic()
        logger.info("Audio mode changed: %s -> %s (reason=%s)", old.value, new_mode.value, reason)
        if self.on_mode_change:
            self.on_mode_change(old, new_mode)
        return True

    def process_transcript(self, text: str) -> bool:
        """Check a recognized phrase for voice trigger words and switch mode.

        Returns True if the text was consumed as a mode-switch command.
        """
        normalized = text.lower().strip().rstrip(".")
        for target_mode, triggers in self._triggers.items():
            for phrase in triggers:
                if phrase in normalized:
                    self.set_mode(target_mode, reason="voice_trigger")
                    return True
        # Any recognized speech resets the activity timer in COMMAND/DICTATION mode
        self._last_activity = time.monotonic()
        return False

    def tick(self, now: Optional[float] = None) -> bool:
        """Call periodically to apply timeout auto-fallback.

        Returns True if mode changed due to timeout.
        """
        t = now if now is not None else time.monotonic()
        if self._mode == AudioMode.COMMAND:
            if t - self._last_activity > self._command_timeout:
                return self.set_mode(self._default_mode, reason="timeout")
        elif self._mode == AudioMode.DICTATION:
            if t - self._last_activity > self._dictation_timeout:
                return self.set_mode(self._default_mode, reason="timeout")
        return False

    def touch(self) -> None:
        """Reset the activity timer (call when speech is detected)."""
        self._last_activity = time.monotonic()
