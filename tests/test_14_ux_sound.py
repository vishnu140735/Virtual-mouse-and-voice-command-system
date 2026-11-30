"""Unit tests for UX Step 3: Subtle Windows Audio Chimes."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import main as app_main
from utils.config import load_config
from utils.sound_feedback import SoundCue, SoundFeedback


def test_sound_feedback_disabled_never_plays():
    sf = SoundFeedback(enabled=False, async_playback=False)
    fake_winsound = MagicMock()
    with patch.dict("sys.modules", {"winsound": fake_winsound}):
        assert sf.play(SoundCue.ACTIVATED) is False
    fake_winsound.Beep.assert_not_called()


def test_sound_feedback_plays_expected_tones():
    sf = SoundFeedback(enabled=True, async_playback=False)
    fake_winsound = MagicMock()
    with patch.dict("sys.modules", {"winsound": fake_winsound}):
        for cue in SoundCue:
            assert sf.play(cue) is True
    assert fake_winsound.Beep.call_count >= len(list(SoundCue))


def test_sound_feedback_handles_winsound_error_gracefully():
    sf = SoundFeedback(enabled=True, async_playback=False)
    fake_winsound = MagicMock()
    fake_winsound.Beep.side_effect = RuntimeError("no audio device")
    with patch.dict("sys.modules", {"winsound": fake_winsound}):
        assert sf.play(SoundCue.CONFIRM_PENDING) is True


def test_config_and_cli_sound_flag():
    cfg = load_config()
    assert cfg["display"]["audio_feedback"] is True
    args = app_main.parse_args(["--no-sound"])
    assert args.no_sound is True
