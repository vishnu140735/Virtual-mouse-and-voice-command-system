"""Tests for post-Phase-11 audit fixes: tray restart, open/send/delete, Whisper path."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app_control.app_profiles import DEFAULT_PROFILE, AppProfileRegistry
from app_control.confirmation_gate import ConfirmationGate, GateState
from audio.dictation import DictationEngine
from audio.intent_parser import CommandAction, _match_grammar
from fusion.coordinator import SystemConfig, ThreadCoordinator
from fusion.engine import FusedIntent, FusionEngine, IntentSource, IntentType
from vision.landmarks import HandLandmarkExtractor


def test_hand_landmark_extractor_reopen_after_close():
    fake_hands_cls = MagicMock()
    fake_mp = MagicMock()
    fake_mp.solutions.hands.Hands = fake_hands_cls

    with patch("vision.landmarks.mp", fake_mp):
        extractor = HandLandmarkExtractor()
        assert extractor.is_ready is True
        extractor.close()
        assert extractor.is_ready is False
        assert extractor.reopen() is True
        assert extractor.is_ready is True


def test_coordinator_reopens_extractor_on_restart():
    cfg = SystemConfig(enable_evaluation=False, enable_audio=False)
    coord = ThreadCoordinator(cfg)
    coord._capture = MagicMock()
    coord._capture.start.return_value = True
    coord._capture.read_frame.return_value = None
    coord._extractor = MagicMock()
    coord._extractor.is_ready = False
    coord._extractor.reopen.side_effect = lambda: setattr(coord._extractor, "is_ready", True) or True

    coord.start()
    try:
        coord._extractor.reopen.assert_called_once()
        assert coord.vision_active is True
    finally:
        coord.stop()


def test_open_app_send_and_delete_grammar_and_fusion():
    fusion = FusionEngine()

    open_intent = _match_grammar("open claude")
    assert open_intent.action == CommandAction.OPEN_APP
    assert open_intent.args["app"] == "claude"
    assert fusion.process_audio_command(open_intent).intent_type == IntentType.OPEN_APP

    launch_intent = _match_grammar("launch notepad")
    assert launch_intent.action == CommandAction.OPEN_APP
    assert launch_intent.args["app"] == "notepad"

    send_intent = _match_grammar("send it")
    assert send_intent.action == CommandAction.SEND
    assert fusion.process_audio_command(send_intent).intent_type == IntentType.SEND

    del_intent = _match_grammar("delete that")
    assert del_intent.action == CommandAction.DELETE
    assert fusion.process_audio_command(del_intent).intent_type == IntentType.DELETE


def test_confirmation_gate_protects_send_delete_and_close():
    stub = MagicMock()
    reg = MagicMock(spec=AppProfileRegistry)
    reg.get_active_profile.return_value = DEFAULT_PROFILE
    gate = ConfirmationGate(executor=stub, registry=reg, always_confirm=[])

    for itype in (IntentType.CLOSE_WINDOW, IntentType.SEND, IntentType.DELETE):
        state = gate.handle(FusedIntent(intent_type=itype, source=IntentSource.AUDIO))
        assert state == GateState.PENDING
        stub.execute.assert_not_called()
        gate.cancel()


def test_dictation_resolves_appdata_whisper_fallback(tmp_path):
    alt_dir = tmp_path / "VirtualMouse" / "models" / "faster-whisper-tiny"
    alt_dir.mkdir(parents=True)
    (alt_dir / "model.bin").write_bytes(b"stub")

    with patch.dict("os.environ", {"APPDATA": str(tmp_path)}):
        resolved = DictationEngine._resolve_download_root(
            str(tmp_path / "missing_local_whisper"), "tiny"
        )
    assert resolved == str(alt_dir)


def test_coordinator_drains_delayed_dictation_results():
    import numpy as np
    from audio.capture_vad import SpeechSegment
    from audio.dictation import DictationResult
    from audio.mode_controller import AudioMode

    cfg = SystemConfig(enable_evaluation=False, enable_vision=False, enable_audio=True)
    coord = ThreadCoordinator(cfg)
    coord._mode_ctrl.set_mode(AudioMode.DICTATION, reason="test")

    seg = SpeechSegment(
        samples=np.zeros(1600, dtype=np.float32),
        sample_rate=16000,
        start_time=0.0,
        end_time=0.1,
    )
    delayed = DictationResult(
        text="hello virtual mouse",
        language="en",
        confidence=0.65,
        duration_sec=0.5,
        segment_id=1,
    )
    # First get_segment returns seg, subsequent calls wait until stop_event is set
    calls = {"seg": 0, "res": 0}

    def fake_get_segment(timeout=0.05):
        calls["seg"] += 1
        if calls["seg"] == 1:
            return seg
        if calls["seg"] >= 3:
            coord._stop_event.set()
        return None

    def fake_get_result(timeout=0.0):
        calls["res"] += 1
        # Simulate slower-than-0.2s Whisper inference: available only on tick 2 drain
        if calls["res"] == 3:
            return delayed
        return None

    coord._vad_pipeline.get_segment = fake_get_segment
    coord._dictation_engine.enqueue = MagicMock()
    coord._dictation_engine.get_result = fake_get_result

    coord._audio_loop()
    intents = []
    while (item := coord.get_intent(timeout=0.05)) is not None:
        intents.append(item)
    text_intents = [i for i in intents if i.intent_type == IntentType.TEXT_INSERT]
    assert len(text_intents) == 1
    assert text_intents[0].text == "hello virtual mouse"


def test_idle_mode_voice_can_confirm_pending_gate():
    import numpy as np
    from audio.capture_vad import SpeechSegment
    from audio.mode_controller import AudioMode

    cfg = SystemConfig(enable_evaluation=False, enable_vision=False, enable_audio=True, dry_run=True)
    coord = ThreadCoordinator(cfg)
    assert coord._mode_ctrl.mode == AudioMode.IDLE

    coord.gate.handle(FusedIntent(intent_type=IntentType.CLOSE_WINDOW, source=IntentSource.AUDIO))
    assert coord.gate.state == GateState.PENDING

    seg = SpeechSegment(
        samples=np.zeros(1600, dtype=np.float32),
        sample_rate=16000,
        start_time=0.0,
        end_time=0.1,
    )

    def fake_get_segment(timeout=0.05):
        coord._stop_event.set()
        return seg

    coord._vad_pipeline.get_segment = fake_get_segment
    coord._intent_parser.transcribe = MagicMock(return_value="yes")

    coord._audio_loop()
    assert coord.gate.state == GateState.CONFIRMED


def test_dictation_logprob_exp_confidence():
    import numpy as np
    from types import SimpleNamespace
    from audio.capture_vad import SpeechSegment

    engine = DictationEngine()
    engine._load_attempted = True
    fake_seg = SimpleNamespace(text="hello there", avg_logprob=-0.6)
    fake_model = MagicMock()
    fake_model.transcribe.return_value = ([fake_seg], SimpleNamespace(language="en"))
    engine._model = fake_model

    seg = SpeechSegment(
        samples=np.zeros(1600, dtype=np.float32),
        sample_rate=16000,
        start_time=0.0,
        end_time=0.1,
    )
    res = engine.transcribe_segment(seg)
    assert res.text == "hello there"
    assert res.confidence > 0.5


def test_windows_clipboard_paste_uses_win32_helper():
    from app_control.executor import OSActionExecutor

    reg = MagicMock(spec=AppProfileRegistry)
    reg.get_active_profile.return_value = DEFAULT_PROFILE
    executor = OSActionExecutor(registry=reg)

    with patch.object(OSActionExecutor, "_set_windows_clipboard", return_value=True) as mock_clip, \
         patch("app_control.executor.sys.platform", "win32"), \
         patch("pyautogui.hotkey") as mock_hk:
        ok = executor.execute(
            FusedIntent(intent_type=IntentType.TEXT_INSERT, source=IntentSource.AUDIO, text="hello")
        )
    assert ok is True
    mock_clip.assert_called_once_with("hello")
    mock_hk.assert_called_once_with("ctrl", "v")


def test_vad_preserves_preroll_and_onset_frames():
    import numpy as np
    from audio.capture_vad import AdaptiveEnergyVAD, AudioChunk

    vad = AdaptiveEnergyVAD(
        sample_rate=16000,
        frame_ms=20,
        min_speech_frames=4,
        max_silence_frames=3,
        pre_roll_frames=5,
    )
    frame_len = vad.frame_samples  # 320 samples (20 ms)

    # Feed 5 quiet pre-roll frames tagged with value 0.001
    for i in range(5):
        vad.process_chunk(AudioChunk(np.full(frame_len, 0.001, dtype=np.float32), 16000, float(i)))

    # Feed 6 speech frames tagged with value 0.5
    for i in range(5, 11):
        vad.process_chunk(AudioChunk(np.full(frame_len, 0.5, dtype=np.float32), 16000, float(i)))

    # Feed trailing silence to close segment
    seg = None
    for i in range(11, 20):
        seg = vad.process_chunk(AudioChunk(np.full(frame_len, 0.0001, dtype=np.float32), 16000, float(i)))
        if seg is not None:
            break

    assert seg is not None
    # Total frames should include 5 pre-roll + all 6 speech onset/body frames + 3 trailing silence = 14
    assert len(seg.samples) == 14 * frame_len


def test_normalize_speech_samples_boosts_quiet_speech_only():
    import numpy as np
    from audio.capture_vad import normalize_speech_samples

    silence = np.full(1600, 1e-5, dtype=np.float32)
    assert np.allclose(normalize_speech_samples(silence), silence)

    quiet_speech = np.full(1600, 0.02, dtype=np.float32)
    boosted = normalize_speech_samples(quiet_speech, target_peak=0.35, max_gain=20.0)
    assert float(np.max(np.abs(boosted))) == pytest.approx(0.35, abs=1e-4)

    loud_speech = np.full(1600, 0.6, dtype=np.float32)
    assert np.allclose(normalize_speech_samples(loud_speech), loud_speech)


def test_three_finger_scroll_accumulates_steady_motion_with_relaxed_thumb():
    from tests.test_16_ux_gestures import _base_pts, _make_hand
    from vision.gesture_classifier import AdaptiveGestureClassifier, GestureType
    from vision.landmarks import INDEX_TIP, MIDDLE_TIP, RING_TIP, THUMB_TIP

    def _hand(dy: float):
        pts = _base_pts(dy=dy)
        pts[THUMB_TIP] = (0.35, 0.60 + dy, 0.0)  # thumb relaxed outward
        pts[INDEX_TIP] = (0.45, 0.35 + dy, 0.0)
        pts[MIDDLE_TIP] = (0.50, 0.32 + dy, 0.0)
        pts[RING_TIP] = (0.55, 0.35 + dy, 0.0)
        return _make_hand(pts)

    clf = AdaptiveGestureClassifier(scroll_motion_thresh=0.015)
    assert clf.predict(_hand(0.0), now=1.0).gesture == GestureType.NONE
    # Small increments (0.006 per frame < 0.015) accumulate across frames
    assert clf.predict(_hand(-0.006), now=1.03).gesture == GestureType.NONE
    assert clf.predict(_hand(-0.012), now=1.06).gesture == GestureType.NONE
    assert clf.predict(_hand(-0.018), now=1.09).gesture == GestureType.SCROLL_UP


def test_vosk_grammar_includes_commands_triggers_and_unk():
    import json
    from audio.intent_parser import VoskIntentParser

    parser = VoskIntentParser(model_path=Path("nonexistent_model_dir"))
    words = set(json.loads(parser._grammar_json))
    assert {"scroll up", "scroll down", "command mode", "dictation mode", "[unk]"}.issubset(words)


def test_three_finger_scroll_survives_brief_two_frame_flicker():
    from tests.test_16_ux_gestures import _base_pts, _make_hand
    from vision.gesture_classifier import AdaptiveGestureClassifier, GestureType
    from vision.landmarks import INDEX_TIP, MIDDLE_TIP, RING_TIP

    def _three(dy: float):
        pts = _base_pts(dy=dy)
        pts[INDEX_TIP] = (0.45, 0.35 + dy, 0.0)
        pts[MIDDLE_TIP] = (0.50, 0.32 + dy, 0.0)
        pts[RING_TIP] = (0.55, 0.35 + dy, 0.0)
        return _make_hand(pts)

    def _flicker(dy: float):
        pts = _base_pts(dy=dy)
        pts[INDEX_TIP] = (0.45, 0.35 + dy, 0.0)
        return _make_hand(pts)

    clf = AdaptiveGestureClassifier(scroll_motion_thresh=0.022)
    assert clf.predict(_three(0.0), now=1.0).gesture == GestureType.NONE
    # Two-frame drop while moving up must NOT erase scroll anchor
    clf.predict(_flicker(-0.015), now=1.03)
    clf.predict(_flicker(-0.020), now=1.06)
    assert clf.predict(_three(-0.028), now=1.09).gesture == GestureType.SCROLL_UP


def test_dictation_triggers_switch_mode_at_moderate_confidence():
    from audio.dictation import DictationResult
    from audio.mode_controller import AudioMode

    cfg = SystemConfig(enable_evaluation=False, enable_vision=False, enable_audio=True)
    coord = ThreadCoordinator(cfg)
    coord._mode_ctrl.set_mode(AudioMode.DICTATION, reason="test")
    res = DictationResult(
        text="Command mode.",
        language="en",
        confidence=0.35,
        duration_sec=0.8,
        segment_id=1,
    )
    coord._handle_dictation_result(res, 1.0)
    assert coord._mode_ctrl.mode == AudioMode.COMMAND


def test_open_app_uses_windows_registry_fallback():
    from app_control.executor import OSActionExecutor

    reg = MagicMock(spec=AppProfileRegistry)
    reg.get_active_profile.return_value = DEFAULT_PROFILE
    executor = OSActionExecutor(registry=reg)

    with patch("app_control.executor.sys.platform", "win32"), \
         patch("app_control.executor.shutil.which", return_value=None), \
         patch.object(OSActionExecutor, "_find_windows_app_path", return_value=r"C:\Fake\chrome.exe"), \
         patch("app_control.executor.os.startfile", create=True) as mock_start, \
         patch("pywinauto.Desktop", side_effect=RuntimeError("skip")):
        ok = executor.execute(
            FusedIntent(
                intent_type=IntentType.OPEN_APP,
                source=IntentSource.AUDIO,
                command_args={"app": "chrome"},
            )
        )
    assert ok is True
    mock_start.assert_called_once_with(r"C:\Fake\chrome.exe")


def test_silero_onnx_vad_and_pipeline_fallback(tmp_path):
    import numpy as np
    from audio.capture_vad import AudioChunk, SileroOnnxVAD, VADPipeline

    vad = SileroOnnxVAD(
        sample_rate=16000,
        speech_prob_threshold=0.45,
        min_speech_chunks=2,
        max_silence_chunks=2,
        pre_roll_chunks=2,
        model_path=tmp_path / "missing.onnx",
    )
    assert vad.is_ready is False

    # Inject a mock ONNX session returning high prob then silence
    probs = iter([0.05, 0.05, 0.85, 0.90, 0.80, 0.05, 0.05])
    fake_sess = MagicMock()
    fake_sess.run.side_effect = lambda _o, feeds: (
        np.array([[next(probs)]], dtype=np.float32),
        np.zeros((2, 1, 128), dtype=np.float32),
    )
    vad._session = fake_sess
    vad._is_ready = True

    seg = None
    for i in range(7):
        res = vad.process_chunk(
            AudioChunk(samples=np.full(512, 0.1, dtype=np.float32), sample_rate=16000, timestamp=float(i))
        )
        if res is not None:
            seg = res
            break

    assert seg is not None
    # 2 pre-roll + 3 speech + 2 trailing silence = 7 windows * 512
    assert len(seg.samples) == 7 * 512

    # Pipeline falls back to energy VAD cleanly when silero model does not exist
    pipe = VADPipeline(
        vad_kwargs={"use_neural_vad": True, "mic_gain": 2.5},
        silero_model_path=tmp_path / "missing.onnx",
    )
    assert pipe.is_neural is False
    pipe.update_vad_settings(mic_gain=4.0, speech_threshold_factor=3.2)
    assert pipe.mic_gain == 4.0
    assert pipe._energy_vad.speech_threshold_factor == 3.2


def test_calibrated_mic_settings_and_dashboard_vu_level():
    from app_ui.dashboard import BentoDashboard
    from app_ui.settings_dialog import compute_calibrated_mic_settings

    gain_q, thresh_q = compute_calibrated_mic_settings([0.0001, 0.0002])
    assert gain_q == 3.0
    assert thresh_q == 0.42

    gain_s, thresh_s = compute_calibrated_mic_settings([0.001], [0.01])
    assert gain_s == 8.0
    assert thresh_s == 0.40

    dash = BentoDashboard()
    dash.set_audio_level(1.5)
    assert dash.get_snapshot()["audio_level"] == 1.0
    dash.set_audio_level(0.42)
    assert dash.get_snapshot()["audio_level"] == pytest.approx(0.42)


def test_dynamic_app_discovery_and_multiword_vosk_grammar():
    import json
    from types import SimpleNamespace
    from app_control.executor import _clean_app_phrase, discover_installed_apps

    assert _clean_app_phrase("Google Chrome") == "google chrome"
    assert _clean_app_phrase("Uninstall Discord") is None

    fake_win = SimpleNamespace(window_text=lambda: "Inbox - Mozilla Thunderbird")
    with patch("pywinauto.Desktop") as mock_desk, patch("app_control.executor.sys.platform", "linux"):
        mock_desk.return_value.windows.return_value = [fake_win]
        apps = discover_installed_apps(include_open_windows=True, max_apps=20)
    assert "mozilla thunderbird" in apps

    open_multi = _match_grammar("open google chrome")
    assert open_multi.action == CommandAction.OPEN_APP
    assert open_multi.args["app"] == "google chrome"

    with patch("fusion.coordinator.discover_installed_apps", return_value=["discord", "google chrome"]):
        coord = ThreadCoordinator(SystemConfig(enable_evaluation=False, enable_vision=False))
    grammar_words = set(json.loads(coord._intent_parser._grammar_json))
    assert {"open discord", "launch discord", "open google chrome", "launch google chrome"}.issubset(
        grammar_words
    )
