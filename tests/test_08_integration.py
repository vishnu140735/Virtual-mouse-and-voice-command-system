"""Phase 8 Integration & Dry-Run Smoke Tests.

Runs end-to-end pipelines against pre-recorded sample landmark sequences,
sample WAV audio clips, and a full dry-run application smoke test.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from unittest.mock import MagicMock, patch
import wave

import numpy as np
import pytest

from app_control.app_profiles import AppProfileRegistry
from app_control.confirmation_gate import ConfirmationGate, GateState
from app_control.executor import OSActionExecutor
from audio.capture_vad import AdaptiveEnergyVAD, AudioChunk, SpeechSegment
from audio.dictation import DictationEngine, DictationResult
from audio.intent_parser import CommandAction, VoskIntentParser
from fusion.engine import FusionEngine, IntentType
import main as app_main
from utils.health_check import ComponentStatus, HealthReport
from vision.activation_control import ActivationController
from vision.gesture_classifier import AdaptiveGestureClassifier, GestureType
from vision.landmarks import HandLandmarks, compute_palm_size

SAMPLE_DIR = Path(__file__).parent / "sample_data"
LANDMARK_DIR = SAMPLE_DIR / "landmarks"
AUDIO_DIR = SAMPLE_DIR / "audio"


def _load_hand(raw_pts: list[list[float]]) -> HandLandmarks:
    pts = [(float(x), float(y), float(z)) for x, y, z in raw_pts]
    pixels = [(int(x * 640), int(y * 480)) for x, y, _ in pts]
    return HandLandmarks(normalized=pts, pixels=pixels, palm_size=compute_palm_size(pts))


def _load_wav_chunks(wav_path: Path, chunk_ms: int = 20) -> list[AudioChunk]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    step = int(sr * chunk_ms / 1000)
    chunks = []
    t = 0.0
    for i in range(0, len(samples) - step + 1, step):
        chunks.append(AudioChunk(samples=samples[i : i + step], sample_rate=sr, timestamp=t))
        t += chunk_ms / 1000.0
    return chunks


# ---------------------------------------------------------------------------
# Landmark Sequence Integration Tests
# ---------------------------------------------------------------------------

class TestLandmarkPipelineIntegration:

    def test_activation_and_move_sequence(self):
        frames = json.loads((LANDMARK_DIR / "activation_and_move.json").read_text(encoding="utf-8"))
        clf = AdaptiveGestureClassifier()
        act = ActivationController(activate_hold_sec=0.5, deactivate_hold_sec=0.5)
        fusion = FusionEngine()
        registry = MagicMock(spec=AppProfileRegistry)
        executor = OSActionExecutor(registry=registry, dry_run=True)
        gate = ConfirmationGate(executor=executor, registry=registry)

        emitted_intents = []
        for item in frames:
            hand = _load_hand(item["landmarks"])
            pred = clf.predict(hand, brightness=item["brightness"], now=item["t"])
            assert pred.gesture == GestureType(item["expected_gesture"])
            ctrl = act.process(pred, now=item["t"])
            intent = fusion.process_vision(ctrl, now=item["t"])
            if intent.intent_type != IntentType.NONE:
                emitted_intents.append(intent.intent_type)
                gate.handle(intent)

        assert IntentType.ACTIVATION_ON in emitted_intents
        assert IntentType.CURSOR_MOVE in emitted_intents
        assert act.is_active is True

    def test_pinch_click_and_drag_sequence(self):
        frames = json.loads((LANDMARK_DIR / "pinch_click_and_drag.json").read_text(encoding="utf-8"))
        clf = AdaptiveGestureClassifier(drag_hold_sec=0.35)
        act = ActivationController(click_cooldown_sec=0.0)
        act.is_active = True
        fusion = FusionEngine()

        emitted_intents = []
        for item in frames:
            hand = _load_hand(item["landmarks"])
            pred = clf.predict(hand, brightness=item["brightness"], now=item["t"])
            assert pred.gesture == GestureType(item["expected_gesture"])
            ctrl = act.process(pred, now=item["t"])
            intent = fusion.process_vision(ctrl, now=item["t"])
            if intent.intent_type != IntentType.NONE:
                emitted_intents.append(intent.intent_type)

        assert emitted_intents == [
            IntentType.LEFT_CLICK,
            IntentType.DRAG_START,
            IntentType.DRAG_END,
        ]

    def test_right_click_and_deactivate_sequence(self):
        frames = json.loads(
            (LANDMARK_DIR / "right_click_and_deactivate.json").read_text(encoding="utf-8")
        )
        clf = AdaptiveGestureClassifier()
        act = ActivationController(deactivate_hold_sec=0.5, click_cooldown_sec=0.0)
        act.is_active = True
        fusion = FusionEngine()

        emitted_intents = []
        for item in frames:
            hand = _load_hand(item["landmarks"])
            pred = clf.predict(hand, brightness=item["brightness"], now=item["t"])
            assert pred.gesture == GestureType(item["expected_gesture"])
            ctrl = act.process(pred, now=item["t"])
            intent = fusion.process_vision(ctrl, now=item["t"])
            if intent.intent_type != IntentType.NONE:
                emitted_intents.append(intent.intent_type)

        assert IntentType.RIGHT_CLICK in emitted_intents
        assert IntentType.ACTIVATION_OFF in emitted_intents
        assert act.is_active is False


# ---------------------------------------------------------------------------
# Sample Audio Clip Integration Tests
# ---------------------------------------------------------------------------

class TestAudioPipelineIntegration:

    def test_sample_audio_clips_end_to_end(self):
        manifest = json.loads((AUDIO_DIR / "manifest.json").read_text(encoding="utf-8"))
        fusion = FusionEngine()
        registry = MagicMock(spec=AppProfileRegistry)
        executor = OSActionExecutor(registry=registry, dry_run=True)

        for entry in manifest:
            wav_path = AUDIO_DIR / entry["file"]
            assert wav_path.exists()

            vad = AdaptiveEnergyVAD(sample_rate=16000, min_speech_frames=4, max_silence_frames=10)
            detected_segment: SpeechSegment | None = None
            for chunk in _load_wav_chunks(wav_path):
                seg = vad.process_chunk(chunk)
                if seg is not None:
                    detected_segment = seg
                    break

            assert detected_segment is not None, f"VAD failed to detect speech in {entry['file']}"

            gate = ConfirmationGate(executor=executor, registry=registry)
            if entry["mode"] == "command":
                parser = VoskIntentParser(model_path=Path("nonexistent_model_dir"))
                parser.transcribe = MagicMock(return_value=entry["transcript"])
                cmd_intent = parser.parse(detected_segment)
                assert cmd_intent.action == CommandAction(entry["expected_action"])

                fused = fusion.process_audio_command(cmd_intent)
                assert fused.intent_type == IntentType(entry["expected_intent"])

                gate_state = gate.handle(fused)
                if fused.intent_type == IntentType.CLOSE_WINDOW:
                    assert gate_state == GateState.PENDING
                else:
                    assert gate_state == GateState.IDLE
            else:
                dict_engine = DictationEngine()
                dict_engine.transcribe_segment = MagicMock(
                    return_value=DictationResult(
                        text=entry["transcript"],
                        language="en",
                        confidence=0.92,
                        duration_sec=detected_segment.duration_sec,
                        segment_id=1,
                    )
                )
                res = dict_engine.transcribe_segment(detected_segment)
                fused = fusion.process_dictation(res.text, confidence=res.confidence)
                assert fused.intent_type == IntentType.TEXT_INSERT
                assert fused.text == entry["transcript"]
                assert gate.handle(fused) == GateState.IDLE


# ---------------------------------------------------------------------------
# Full Dry-Run Application Smoke Test
# ---------------------------------------------------------------------------

class TestDryRunSmokeTest:

    def test_main_dry_run_pipeline_wires_cleanly(self):
        """Launch main.run in --dry-run --no-window mode and verify zero OS side-effects."""
        frames = json.loads((LANDMARK_DIR / "activation_and_move.json").read_text(encoding="utf-8"))
        hands = [_load_hand(item["landmarks"]) for item in frames]

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (True, np.full((480, 640, 3), 128, dtype=np.uint8))

        fake_health = HealthReport(
            camera=ComponentStatus("webcam", True, "Mock cam"),
            microphone=ComponentStatus("microphone", False, "Disabled"),
            hand_landmarker_model=ComponentStatus("mediapipe_hands", True, "Mock"),
            vosk_model=ComponentStatus("vosk_model", False, "Disabled"),
            whisper_model=ComponentStatus("whisper_model", False, "Disabled"),
        )

        call_counter = {"n": 0}

        def fake_extract(rgb):
            idx = min(call_counter["n"], len(hands) - 1)
            call_counter["n"] += 1
            return hands[idx]

        def stop_after_short_run(_sec):
            if call_counter["n"] >= 4:
                raise KeyboardInterrupt

        with patch("main.run_health_check", return_value=fake_health), \
             patch("vision.capture.cv2.VideoCapture", return_value=fake_cap), \
             patch("vision.landmarks.HandLandmarkExtractor.extract", side_effect=fake_extract), \
             patch("vision.landmarks.HandLandmarkExtractor.close"), \
             patch("fusion.coordinator.HandLandmarkExtractor") as mock_ext_cls, \
             patch("main.time.sleep", side_effect=stop_after_short_run), \
             patch("pyautogui.moveTo") as mock_move, \
             patch("pyautogui.click") as mock_click, \
             patch("pyautogui.hotkey") as mock_hotkey:

            ext_inst = mock_ext_cls.return_value
            ext_inst.is_ready = True
            ext_inst.extract.side_effect = fake_extract

            args = app_main.parse_args(["--no-window", "--no-audio", "--no-eval", "--dry-run"])
            exit_code = app_main.run(args)

        assert exit_code == 0
        mock_move.assert_not_called()
        mock_click.assert_not_called()
        mock_hotkey.assert_not_called()
