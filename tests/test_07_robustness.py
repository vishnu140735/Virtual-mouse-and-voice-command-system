"""Unit tests for Phase 7: Robustness, Config, Logging, Health Check, and Degradation."""

from __future__ import annotations

import logging
from pathlib import Path
import re
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app_control.app_profiles import AppProfileRegistry
from app_control.executor import OSActionExecutor
from audio.capture_vad import AudioCaptureModule, SpeechSegment
from audio.intent_parser import CommandAction, VoskIntentParser
from fusion.coordinator import SystemConfig, ThreadCoordinator
from fusion.engine import FusedIntent, IntentSource, IntentType
import main as app_main
from utils.config import DEFAULT_CONFIG, load_config
from utils.health_check import ComponentStatus, run_health_check
from utils.logger import get_logger, setup_logging
from vision.capture import VideoCaptureModule
from vision.gesture_classifier import AdaptiveGestureClassifier, GestureType
from vision.landmarks import HandLandmarks, HandLandmarkExtractor, compute_palm_size


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

class TestYamlConfig:

    def test_loads_repo_config_yaml(self):
        cfg = load_config()
        assert cfg["vision"]["camera_index"] == 0
        assert cfg["audio"]["sample_rate"] == 16000
        assert len(cfg["audio"]["command_grammar"]) > 0
        assert "browser" in cfg["app_control"]["profiles"]

    def test_missing_config_falls_back_to_defaults(self, tmp_path):
        cfg = load_config(tmp_path / "does_not_exist.yaml")
        assert cfg == DEFAULT_CONFIG

    def test_invalid_yaml_falls_back_to_defaults(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("- not\n- a\n- mapping\n", encoding="utf-8")
        cfg = load_config(bad)
        assert cfg == DEFAULT_CONFIG

    def test_partial_yaml_deep_merges_with_defaults(self, tmp_path):
        partial = tmp_path / "partial.yaml"
        partial.write_text("vision:\n  camera_index: 2\n", encoding="utf-8")
        cfg = load_config(partial)
        assert cfg["vision"]["camera_index"] == 2
        assert cfg["vision"]["frame_width"] == 640
        assert cfg["audio"]["sample_rate"] == 16000

    def test_system_config_from_yaml_dict(self):
        cfg = load_config()
        sc = SystemConfig.from_yaml_dict(cfg)
        assert sc.min_gesture_confidence == 0.60
        assert sc.min_command_confidence == 0.60
        assert sc.vosk_model_path == "models/vosk-model-small-en-us-0.15"

    def test_custom_app_profile_from_config(self):
        cfg = load_config()
        reg = AppProfileRegistry(profiles_config=cfg["app_control"]["profiles"])
        assert reg.get_profile_for_exe("chrome.exe").scroll_lines == 5
        assert reg.get_profile_for_exe("Code.exe").name == "VS Code"

    def test_custom_grammar_from_config(self):
        cfg = load_config()
        parser = VoskIntentParser(
            model_path=Path("nonexistent_model_dir"),
            custom_grammar=cfg["audio"]["command_grammar"],
        )
        assert parser.parse_text("scroll down").action == CommandAction.SCROLL_DOWN


# ---------------------------------------------------------------------------
# Logging tests
# ---------------------------------------------------------------------------

class TestStructuredLogging:

    def test_setup_logging_writes_rotating_file(self, tmp_path):
        log_file = tmp_path / "vm.log"
        setup_logging(log_file=str(log_file), level="INFO", force=True)
        log = get_logger("test_phase7")
        log.info("Phase 7 info test")
        log.warning("Phase 7 warning test")
        for handler in logging.getLogger("virtual_mouse").handlers:
            handler.flush()
        assert log_file.exists()
        content = log_file.read_text(encoding="utf-8")
        assert "Phase 7 info test" in content
        assert "Phase 7 warning test" in content

    def test_no_print_statements_in_runtime_code(self):
        root = Path(__file__).parent.parent
        offenders = []
        for py_file in root.rglob("*.py"):
            if any(part in py_file.parts for part in (".venv", "tests", ".pytest_cache", "dist", "build")):
                continue
            for lineno, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), 1):
                if re.search(r"\bprint\s*\(", line):
                    offenders.append(f"{py_file}:{lineno}")
        assert offenders == []


# ---------------------------------------------------------------------------
# Health check tests
# ---------------------------------------------------------------------------

class TestHealthCheck:

    def test_health_check_reports_missing_items_and_degraded_modes(self, tmp_path):
        cfg = load_config()
        cfg["models"]["hand_landmarker_path"] = str(tmp_path / "missing.task")
        cfg["models"]["vosk_model_path"] = str(tmp_path / "missing_vosk")
        cfg["models"]["whisper_cache_dir"] = str(tmp_path / "missing_whisper")

        with patch("utils.health_check._check_camera", return_value=ComponentStatus("webcam", False, "No cam")), \
             patch("utils.health_check._check_microphone", return_value=ComponentStatus("microphone", False, "No mic")), \
             patch("utils.health_check._check_hand_landmarker", return_value=ComponentStatus("mediapipe_hands", False, "Missing task")), \
             patch("utils.health_check._check_vosk_model", return_value=ComponentStatus("vosk_model", False, "Missing vosk")), \
             patch("utils.health_check._check_whisper_model", return_value=ComponentStatus("whisper_model", False, "Missing whisper")):
            report = run_health_check(cfg)

        assert not report.can_start
        assert len(report.missing_items) == 5
        assert "vision-unavailable" in report.degraded_modes
        assert "gesture-only (audio disabled/unavailable)" in report.degraded_modes

    def test_health_check_allows_gesture_only_start(self):
        cfg = load_config()
        with patch("utils.health_check._check_camera", return_value=ComponentStatus("webcam", True, "OK")), \
             patch("utils.health_check._check_hand_landmarker", return_value=ComponentStatus("mediapipe_hands", True, "OK")), \
             patch("utils.health_check._check_microphone", return_value=ComponentStatus("microphone", False, "No mic")), \
             patch("utils.health_check._check_vosk_model", return_value=ComponentStatus("vosk_model", False, "Missing")), \
             patch("utils.health_check._check_whisper_model", return_value=ComponentStatus("whisper_model", False, "Missing")):
            report = run_health_check(cfg)

        assert report.vision_ready
        assert not report.audio_ready
        assert report.can_start
        assert "gesture-only (audio disabled/unavailable)" in report.degraded_modes


# ---------------------------------------------------------------------------
# Graceful degradation & error handling
# ---------------------------------------------------------------------------

class TestGracefulDegradation:

    def test_hand_landmarker_missing_model_degrades_gracefully(self, tmp_path):
        with patch("vision.landmarks.mp") as mock_mp, \
             patch("vision.landmarks._resolve_task_model_path", return_value=None):
            del mock_mp.solutions  # simulate MediaPipe 1.2.3 without solutions
            extractor = HandLandmarkExtractor(model_path=tmp_path / "missing.task")

        assert not extractor.is_ready
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        assert extractor.extract(frame) is None
        extractor.close()

    def test_webcam_unavailable_returns_false_without_crash(self):
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = False
        with patch("vision.capture.cv2.VideoCapture", return_value=fake_cap):
            cap = VideoCaptureModule(camera_index=99)
            assert cap.start() is False
            assert cap.read_frame() is None
            cap.release()

    def test_microphone_unavailable_returns_false_without_crash(self):
        with patch("audio.capture_vad.sd.InputStream", side_effect=RuntimeError("No mic")):
            audio_cap = AudioCaptureModule()
            assert audio_cap.start() is False
            audio_cap.stop()

    def test_low_confidence_gesture_suppressed(self):
        pts = [(0.5, 0.5, 0.0) for _ in range(21)]
        pts[0] = (0.5, 0.8, 0.0)
        pts[9] = (0.5, 0.6, 0.0)
        hand = HandLandmarks(normalized=pts, pixels=[(320, 240)] * 21, palm_size=compute_palm_size(pts))

        mock_model = MagicMock()
        mock_model.predict_proba.return_value = np.array([[0.35, 0.65]])
        mock_model.classes_ = np.array(["move", "left_click"])

        clf = AdaptiveGestureClassifier(min_confidence=0.80, sklearn_model=mock_model)
        pred = clf.predict(hand, now=1.0)
        assert pred.gesture == GestureType.NONE
        assert pred.confidence == pytest.approx(0.65)

    def test_low_confidence_voice_command_suppressed(self):
        parser = VoskIntentParser(model_path=Path("missing"), min_confidence=0.95)
        parser.transcribe = MagicMock(return_value="scroll up")
        seg = SpeechSegment(np.zeros(1600, dtype=np.float32), 16000, 0.0, 0.1)
        intent = parser.parse(seg)
        assert intent.action == CommandAction.UNKNOWN

    def test_open_app_missing_target_does_not_crash(self):
        exec_obj = OSActionExecutor()
        intent = FusedIntent(
            intent_type=IntentType.OPEN_APP,
            source=IntentSource.AUDIO,
            command_args={"app": "definitely_nonexistent_app_xyz_123"},
        )
        assert exec_obj.execute(intent) is False

    def test_dry_run_executor_does_not_call_pyautogui(self):
        exec_obj = OSActionExecutor(dry_run=True)
        with patch("pyautogui.click") as mock_click:
            ok = exec_obj.execute(
                FusedIntent(intent_type=IntentType.LEFT_CLICK, source=IntentSource.VISION)
            )
        assert ok is True
        mock_click.assert_not_called()

    def test_coordinator_degrades_to_gesture_only_when_audio_fails(self):
        cfg = SystemConfig(enable_evaluation=False, hand_landmarker_path="models/missing.task")
        coord = ThreadCoordinator(cfg)
        coord._capture = MagicMock()
        coord._capture.start.return_value = True
        coord._capture.read_frame.return_value = None
        coord._extractor = MagicMock()
        coord._extractor.is_ready = True
        coord._vad_pipeline = MagicMock()
        coord._vad_pipeline.is_available = False

        coord.start()
        try:
            assert coord.vision_active is True
            assert coord.audio_active is False
        finally:
            coord.stop()

    def test_main_aborts_cleanly_when_health_check_fails(self):
        args = app_main.parse_args(["--no-window", "--no-eval"])
        failed_report = MagicMock()
        failed_report.can_start = False
        failed_report.missing_items = ["webcam", "microphone"]

        with patch("main.run_health_check", return_value=failed_report):
            code = app_main.run(args)
        assert code == 1

    def test_global_exception_handler_runs_cleanup(self):
        cleanup = MagicMock()
        orig_hook = sys.excepthook
        try:
            app_main.install_global_exception_handlers(cleanup_cb=cleanup)
            try:
                raise RuntimeError("boom")
            except RuntimeError as exc:
                sys.excepthook(type(exc), exc, exc.__traceback__)
            cleanup.assert_called_once()
        finally:
            sys.excepthook = orig_hook
