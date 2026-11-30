"""Unit tests for Phase 2 Audio Modules (M5-M8).

All tests are fully offline — no microphone, no downloaded models required.
"""

from __future__ import annotations

import time
import numpy as np
import pytest

from audio.capture_vad import (
    AdaptiveEnergyVAD,
    AudioChunk,
    AudioCaptureModule,
    SpeechSegment,
)
from audio.mode_controller import AudioMode, ModeController
from audio.intent_parser import CommandAction, VoskIntentParser, _match_grammar
from audio.dictation import DictationEngine


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)


def _make_chunk(amplitude: float, n_frames: int = 10, t: float = 1.0) -> AudioChunk:
    """Synthesise an AudioChunk of pure tone with given RMS amplitude."""
    samples = np.full(FRAME_SAMPLES * n_frames, amplitude, dtype=np.float32)
    return AudioChunk(samples=samples, sample_rate=SAMPLE_RATE, timestamp=t)


def _make_segment(duration_sec: float = 1.0) -> SpeechSegment:
    n = int(SAMPLE_RATE * duration_sec)
    return SpeechSegment(
        samples=np.zeros(n, dtype=np.float32),
        sample_rate=SAMPLE_RATE,
        start_time=0.0,
        end_time=duration_sec,
    )


# ---------------------------------------------------------------------------
# M5: VAD Tests
# ---------------------------------------------------------------------------

class TestAdaptiveEnergyVAD:

    def test_silence_produces_no_segment(self):
        vad = AdaptiveEnergyVAD(sample_rate=SAMPLE_RATE)
        for _ in range(50):
            result = vad.process_chunk(_make_chunk(amplitude=0.0001, t=1.0))
        assert result is None
        assert not vad.is_speaking

    def test_loud_speech_starts_speaking(self):
        vad = AdaptiveEnergyVAD(sample_rate=SAMPLE_RATE, min_speech_frames=3)
        # Feed 20 loud frames to trigger speech
        for i in range(20):
            vad.process_chunk(_make_chunk(amplitude=0.5, n_frames=1, t=float(i)))
        assert vad.is_speaking

    def test_speech_then_silence_produces_segment(self):
        vad = AdaptiveEnergyVAD(
            sample_rate=SAMPLE_RATE,
            min_speech_frames=3,
            max_silence_frames=5,
        )
        # Warm up noise floor with quiet
        for i in range(10):
            vad.process_chunk(_make_chunk(amplitude=0.0001, n_frames=5, t=float(i)))

        # Speak loudly for a while
        for i in range(10, 30):
            vad.process_chunk(_make_chunk(amplitude=0.6, n_frames=1, t=float(i)))

        # Then go silent — should eventually produce a segment
        segment = None
        for i in range(30, 60):
            result = vad.process_chunk(_make_chunk(amplitude=0.0001, n_frames=1, t=float(i)))
            if result is not None:
                segment = result
                break

        assert segment is not None
        assert isinstance(segment, SpeechSegment)
        assert segment.duration_sec > 0

    def test_reset_clears_speaking_state(self):
        vad = AdaptiveEnergyVAD(sample_rate=SAMPLE_RATE, min_speech_frames=2)
        for i in range(10):
            vad.process_chunk(_make_chunk(amplitude=0.6, n_frames=1, t=float(i)))
        vad.reset()
        assert not vad.is_speaking

    def test_noise_floor_adapts(self):
        vad = AdaptiveEnergyVAD(sample_rate=SAMPLE_RATE)
        initial_floor = vad.noise_floor  # 0.005 by default
        # Feed amplitude BELOW speech threshold (0.005 * 2.8 = 0.014)
        # but ABOVE min_noise_floor (0.0003) so VAD treats it as noise and adapts
        for i in range(100):
            vad.process_chunk(_make_chunk(amplitude=0.008, n_frames=5, t=float(i)))
        # Noise floor should have adapted upward toward 0.008
        assert vad.noise_floor > initial_floor

    def test_speech_segment_duration(self):
        seg = _make_segment(duration_sec=2.5)
        assert abs(seg.duration_sec - 2.5) < 1e-6


# ---------------------------------------------------------------------------
# M6: Mode Controller Tests
# ---------------------------------------------------------------------------

class TestModeController:

    def test_default_mode_is_idle(self):
        mc = ModeController()
        assert mc.mode == AudioMode.IDLE

    def test_set_mode_changes_mode(self):
        mc = ModeController()
        changed = mc.set_mode(AudioMode.COMMAND)
        assert changed
        assert mc.mode == AudioMode.COMMAND

    def test_set_same_mode_returns_false(self):
        mc = ModeController(default_mode=AudioMode.COMMAND)
        assert not mc.set_mode(AudioMode.COMMAND)

    def test_on_mode_change_callback(self):
        events = []
        mc = ModeController(on_mode_change=lambda old, new: events.append((old, new)))
        mc.set_mode(AudioMode.DICTATION)
        assert len(events) == 1
        assert events[0] == (AudioMode.IDLE, AudioMode.DICTATION)

    def test_voice_trigger_command_mode(self):
        mc = ModeController()
        consumed = mc.process_transcript("command mode please")
        assert consumed
        assert mc.mode == AudioMode.COMMAND

    def test_voice_trigger_dictation_mode(self):
        mc = ModeController()
        consumed = mc.process_transcript("start typing now")
        assert consumed
        assert mc.mode == AudioMode.DICTATION

    def test_voice_trigger_idle(self):
        mc = ModeController(default_mode=AudioMode.COMMAND)
        mc.set_mode(AudioMode.COMMAND)
        consumed = mc.process_transcript("stop listening")
        assert consumed
        assert mc.mode == AudioMode.IDLE

    def test_non_trigger_phrase_not_consumed(self):
        mc = ModeController()
        mc.set_mode(AudioMode.COMMAND)
        consumed = mc.process_transcript("scroll down please")
        assert not consumed
        assert mc.mode == AudioMode.COMMAND

    def test_command_timeout_reverts_to_default(self):
        mc = ModeController(
            default_mode=AudioMode.IDLE,
            command_timeout_sec=0.5,
        )
        mc.set_mode(AudioMode.COMMAND)
        time.sleep(0.6)
        changed = mc.tick()
        assert changed
        assert mc.mode == AudioMode.IDLE

    def test_tick_no_timeout_does_not_change(self):
        mc = ModeController(command_timeout_sec=10.0)
        mc.set_mode(AudioMode.COMMAND)
        changed = mc.tick()
        assert not changed


# ---------------------------------------------------------------------------
# M7: Intent Parser Tests (grammar-only, no Vosk model needed)
# ---------------------------------------------------------------------------

class TestVoskIntentParser:

    def test_grammar_scroll_up(self):
        intent = _match_grammar("scroll up please")
        assert intent.action == CommandAction.SCROLL_UP

    def test_grammar_scroll_down(self):
        intent = _match_grammar("scroll down")
        assert intent.action == CommandAction.SCROLL_DOWN

    def test_grammar_close_window(self):
        intent = _match_grammar("close window")
        assert intent.action == CommandAction.CLOSE_WINDOW

    def test_grammar_close_tab_has_arg(self):
        intent = _match_grammar("close tab")
        assert intent.action == CommandAction.CLOSE_WINDOW
        assert intent.args.get("target") == "tab"

    def test_grammar_screenshot(self):
        intent = _match_grammar("take screenshot now")
        assert intent.action == CommandAction.SCREENSHOT

    def test_grammar_undo(self):
        intent = _match_grammar("undo that")
        assert intent.action == CommandAction.UNDO

    def test_grammar_copy_paste(self):
        assert _match_grammar("copy this").action == CommandAction.COPY
        assert _match_grammar("paste here").action == CommandAction.PASTE

    def test_grammar_volume(self):
        assert _match_grammar("volume up").action == CommandAction.VOLUME_UP
        assert _match_grammar("volume down").action == CommandAction.VOLUME_DOWN
        assert _match_grammar("mute").action == CommandAction.MUTE

    def test_grammar_play_pause(self):
        assert _match_grammar("play pause").action == CommandAction.PLAY_PAUSE
        assert _match_grammar("pause the music").action == CommandAction.PLAY_PAUSE

    def test_grammar_unknown(self):
        intent = _match_grammar("hello world")
        assert intent.action == CommandAction.UNKNOWN
        assert intent.confidence == 0.0

    def test_parser_parse_text_no_model(self):
        parser = VoskIntentParser.__new__(VoskIntentParser)
        parser._vosk_ready = False
        parser._model = None
        parser._recogniser = None
        parser._model_path = None
        intent = parser.parse_text("undo")
        assert intent.action == CommandAction.UNDO

    def test_grammar_next_tab(self):
        intent = _match_grammar("next tab")
        assert intent.action == CommandAction.SWITCH_TAB
        assert intent.args.get("direction") == "next"

    def test_grammar_select_all(self):
        intent = _match_grammar("select all text")
        assert intent.action == CommandAction.SELECT_ALL

    def test_grammar_longest_match_wins(self):
        # "close tab" should match before "close"
        intent = _match_grammar("close tab please")
        assert intent.args.get("target") == "tab"


# ---------------------------------------------------------------------------
# M8: Dictation Engine Tests (no model download needed)
# ---------------------------------------------------------------------------

class TestDictationEngine:

    def test_engine_not_ready_without_model(self):
        engine = DictationEngine()
        # Don't call warmup() — model not downloaded
        # is_ready depends on whether faster-whisper is importable AND model loaded
        # We only check that the engine doesn't crash when not ready
        assert isinstance(engine.is_ready, bool)

    def test_transcribe_returns_placeholder_when_not_ready(self):
        engine = DictationEngine()
        # Force not-ready state: mark load as already attempted so _load_model skips download
        engine._load_attempted = True
        engine._model = None
        segment = _make_segment(duration_sec=1.0)
        result = engine.transcribe_segment(segment)
        assert isinstance(result.text, str)
        assert result.segment_id == 1
        assert result.duration_sec == pytest.approx(1.0, abs=0.01)

    def test_dictation_result_dataclass(self):
        from audio.dictation import DictationResult
        dr = DictationResult(
            text="hello world",
            language="en",
            confidence=0.85,
            duration_sec=1.5,
            segment_id=42,
        )
        assert dr.text == "hello world"
        assert dr.segment_id == 42

    def test_enqueue_and_start_stop(self):
        engine = DictationEngine()
        engine.start()
        segment = _make_segment(0.5)
        engine.enqueue(segment)
        time.sleep(0.3)
        engine.stop()  # Should not hang
