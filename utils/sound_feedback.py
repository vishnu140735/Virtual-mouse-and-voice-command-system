"""Non-blocking Windows audio chimes for eyes-free state feedback."""

from __future__ import annotations

from enum import Enum
import threading
from typing import Dict, Tuple

from utils.logger import get_logger

logger = get_logger(__name__)


class SoundCue(str, Enum):
    """Supported feedback chimes."""

    ACTIVATED = "activated"
    DEACTIVATED = "deactivated"
    MODE_COMMAND = "mode_command"
    MODE_DICTATION = "mode_dictation"
    MODE_IDLE = "mode_idle"
    CONFIRM_PENDING = "confirm_pending"
    CONFIRMED = "confirmed"
    CANCELLED = "cancelled"


_TONES: Dict[SoundCue, Tuple[Tuple[int, int], ...]] = {
    SoundCue.ACTIVATED: ((660, 65), (880, 85)),
    SoundCue.DEACTIVATED: ((660, 65), (440, 85)),
    SoundCue.MODE_COMMAND: ((784, 70),),
    SoundCue.MODE_DICTATION: ((784, 55), (988, 75)),
    SoundCue.MODE_IDLE: ((523, 60),),
    SoundCue.CONFIRM_PENDING: ((880, 75), (880, 75)),
    SoundCue.CONFIRMED: ((1046, 80),),
    SoundCue.CANCELLED: ((392, 90),),
}


def _play_sequence(sequence: Tuple[Tuple[int, int], ...]) -> None:
    try:
        import winsound

        for freq, dur_ms in sequence:
            winsound.Beep(freq, dur_ms)
    except Exception as exc:
        logger.debug("Audio chime skipped (%s).", exc)


class SoundFeedback:
    """Plays subtle, asynchronous audio chimes on state transitions."""

    def __init__(self, enabled: bool = True, async_playback: bool = True) -> None:
        self.enabled = enabled
        self.async_playback = async_playback

    def play(self, cue: SoundCue) -> bool:
        """Play the requested SoundCue if enabled. Returns True if dispatched."""
        if not self.enabled:
            return False
        sequence = _TONES.get(cue)
        if not sequence:
            return False
        if self.async_playback:
            threading.Thread(
                target=_play_sequence,
                args=(sequence,),
                daemon=True,
                name=f"chime-{cue.value}",
            ).start()
        else:
            _play_sequence(sequence)
        return True
