"""M13-M14: Thread Coordinator.

Owns and manages the lifecycle of background threads (vision, audio, dictation)
with graceful degradation when hardware or model files are unavailable.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import pyautogui

from app_control.app_profiles import AppProfileRegistry
from app_control.confirmation_gate import ConfirmationGate
from app_control.executor import OSActionExecutor, discover_installed_apps
from audio.capture_vad import VADPipeline
from audio.dictation import DictationEngine
from audio.intent_parser import VoskIntentParser
from audio.mode_controller import AudioMode, ModeController
from evaluation.harness import EvaluationHarness
from fusion.engine import FusedIntent, FusionEngine, IntentType
from utils.logger import get_logger
from vision.activation_control import ActivationController
from vision.capture import VideoCaptureModule
from vision.gesture_classifier import AdaptiveGestureClassifier, GestureType
from vision.landmarks import HandLandmarkExtractor

logger = get_logger(__name__)


@dataclass
class SystemConfig:
    """Runtime configuration for the whole system."""

    # Vision
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    mirror: bool = True
    gesture_smoothing: float = 0.35
    cursor_deadzone_px: int = 3
    adaptive_1euro: bool = True
    one_euro_min_cutoff: float = 1.2
    one_euro_beta: float = 0.015
    pinch_stabilize: bool = True
    frame_margin: float = 0.15
    activation_hold_sec: float = 0.5
    deactivation_hold_sec: float = 0.5
    click_cooldown_sec: float = 0.35
    base_pinch_ratio: float = 0.35
    base_two_finger_ratio: float = 0.38
    drag_hold_sec: float = 0.35
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.7
    min_gesture_confidence: float = 0.60
    reconnect_after_failures: int = 15
    reconnect_interval_sec: float = 2.0

    # Audio
    enable_audio: bool = True
    enable_vision: bool = True
    sample_rate: int = 16000
    audio_device: Optional[int] = None
    command_timeout_sec: float = 8.0
    dictation_timeout_sec: float = 20.0
    min_command_confidence: float = 0.60
    min_dictation_confidence: float = 0.40

    # Models
    hand_landmarker_path: str = "models/hand_landmarker.task"
    vosk_model_path: str = "models/vosk-model-small-en-us-0.15"
    whisper_model_size: str = "tiny"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    whisper_language: str = "en"
    whisper_cache_dir: str = "models/whisper"
    silero_vad_path: str = "models/silero_vad.onnx"

    # Fusion & App Control
    audio_suppression_sec: float = 0.20
    confirm_timeout_sec: float = 4.0
    scroll_speed_factor: float = 40.0
    dry_run: bool = False

    # Display
    show_debug_window: bool = True

    # Evaluation
    enable_evaluation: bool = True
    eval_log_path: str = "logs/eval.jsonl"

    # Optional raw YAML dictionary for grammar, triggers, and profiles
    raw_config: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml_dict(cls, cfg: Dict[str, Any]) -> "SystemConfig":
        """Build a SystemConfig from the parsed config.yaml dictionary."""
        vision = cfg.get("vision", {})
        audio = cfg.get("audio", {})
        models = cfg.get("models", {})
        fusion = cfg.get("fusion", {})
        app_ctrl = cfg.get("app_control", {})
        evaluation = cfg.get("evaluation", {})
        display = cfg.get("display", {})

        return cls(
            camera_index=int(vision.get("camera_index", 0)),
            frame_width=int(vision.get("frame_width", 640)),
            frame_height=int(vision.get("frame_height", 480)),
            mirror=bool(vision.get("mirror", True)),
            gesture_smoothing=float(vision.get("cursor_smoothing", 0.35)),
            cursor_deadzone_px=int(vision.get("cursor_deadzone_px", 3)),
            adaptive_1euro=bool(vision.get("adaptive_1euro", True)),
            one_euro_min_cutoff=float(vision.get("one_euro_min_cutoff", 1.2)),
            one_euro_beta=float(vision.get("one_euro_beta", 0.015)),
            pinch_stabilize=bool(vision.get("pinch_stabilize", True)),
            frame_margin=float(vision.get("frame_margin", 0.15)),
            activation_hold_sec=float(vision.get("activate_hold_sec", 0.5)),
            deactivation_hold_sec=float(vision.get("deactivate_hold_sec", 0.5)),
            click_cooldown_sec=float(vision.get("click_cooldown_sec", 0.35)),
            base_pinch_ratio=float(vision.get("base_pinch_ratio", 0.35)),
            base_two_finger_ratio=float(vision.get("base_two_finger_ratio", 0.38)),
            drag_hold_sec=float(vision.get("drag_hold_sec", 0.35)),
            min_detection_confidence=float(vision.get("min_detection_confidence", 0.7)),
            min_tracking_confidence=float(vision.get("min_tracking_confidence", 0.7)),
            min_gesture_confidence=float(vision.get("min_gesture_confidence", 0.60)),
            reconnect_after_failures=int(vision.get("reconnect_after_failures", 15)),
            reconnect_interval_sec=float(vision.get("reconnect_interval_sec", 2.0)),
            enable_audio=bool(audio.get("enabled", True)),
            sample_rate=int(audio.get("sample_rate", 16000)),
            audio_device=audio.get("device"),
            command_timeout_sec=float(audio.get("command_timeout_sec", 8.0)),
            dictation_timeout_sec=float(audio.get("dictation_timeout_sec", 20.0)),
            min_command_confidence=float(audio.get("min_command_confidence", 0.60)),
            min_dictation_confidence=float(audio.get("min_dictation_confidence", 0.40)),
            hand_landmarker_path=str(models.get("hand_landmarker_path", "models/hand_landmarker.task")),
            vosk_model_path=str(models.get("vosk_model_path", "models/vosk-model-small-en-us-0.15")),
            whisper_model_size=str(models.get("whisper_model_size", "tiny")),
            whisper_device=str(models.get("whisper_device", "cpu")),
            whisper_compute_type=str(models.get("whisper_compute_type", "int8")),
            whisper_language=str(models.get("whisper_language", "en")),
            whisper_cache_dir=str(models.get("whisper_cache_dir", "models/whisper")),
            silero_vad_path=str(models.get("silero_vad_path", "models/silero_vad.onnx")),
            audio_suppression_sec=float(fusion.get("audio_command_suppression_sec", 0.20)),
            confirm_timeout_sec=float(app_ctrl.get("confirm_timeout_sec", 4.0)),
            scroll_speed_factor=float(app_ctrl.get("scroll_speed_factor", 40.0)),
            show_debug_window=bool(display.get("show_debug_window", True)),
            enable_evaluation=bool(evaluation.get("enabled", True)),
            eval_log_path=str(evaluation.get("log_path", "logs/eval.jsonl")),
            raw_config=cfg,
        )


def _build_mode_triggers(raw_audio: Dict[str, Any]) -> Optional[Dict[AudioMode, list[str]]]:
    raw_triggers = raw_audio.get("mode_triggers")
    if not isinstance(raw_triggers, dict):
        return None
    mapping = {}
    for key, mode in (("command", AudioMode.COMMAND), ("dictation", AudioMode.DICTATION), ("idle", AudioMode.IDLE)):
        if key in raw_triggers and isinstance(raw_triggers[key], list):
            mapping[mode] = [str(p).lower() for p in raw_triggers[key]]
    return mapping or None


class ThreadCoordinator:
    """Manages all worker threads and exposes a FusedIntent output queue."""

    def __init__(self, config: Optional[SystemConfig] = None) -> None:
        self.config = config or SystemConfig()
        self._output: queue.Queue[FusedIntent] = queue.Queue(maxsize=512)
        self._stop_event = threading.Event()

        raw_audio = self.config.raw_config.get("audio", {})
        raw_app = self.config.raw_config.get("app_control", {})

        # Vision pipeline components
        self._capture = VideoCaptureModule(
            camera_index=self.config.camera_index,
            frame_width=self.config.frame_width,
            frame_height=self.config.frame_height,
            mirror=self.config.mirror,
        )
        self._extractor = HandLandmarkExtractor(
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
            model_path=self.config.hand_landmarker_path,
        )
        self._classifier = AdaptiveGestureClassifier(
            base_pinch_ratio=self.config.base_pinch_ratio,
            base_two_finger_ratio=self.config.base_two_finger_ratio,
            drag_hold_sec=self.config.drag_hold_sec,
            min_confidence=self.config.min_gesture_confidence,
        )
        try:
            screen_w, screen_h = pyautogui.size()
        except Exception:
            screen_w, screen_h = 1920, 1080
        self._activation_ctrl = ActivationController(
            screen_width=screen_w,
            screen_height=screen_h,
            frame_margin=self.config.frame_margin,
            activate_hold_sec=self.config.activation_hold_sec,
            deactivate_hold_sec=self.config.deactivation_hold_sec,
            click_cooldown_sec=self.config.click_cooldown_sec,
            smoothing=self.config.gesture_smoothing,
            deadzone_px=self.config.cursor_deadzone_px,
            adaptive_1euro=self.config.adaptive_1euro,
            min_cutoff=self.config.one_euro_min_cutoff,
            beta=self.config.one_euro_beta,
            pinch_stabilize=self.config.pinch_stabilize,
        )

        # Audio pipeline components
        self._vad_pipeline = VADPipeline(
            sample_rate=self.config.sample_rate,
            device=self.config.audio_device,
            vad_kwargs=raw_audio.get("vad"),
            silero_model_path=self.config.silero_vad_path,
        )
        extra_phrases = []
        for triggers in (_build_mode_triggers(raw_audio) or {}).values():
            extra_phrases.extend(triggers)
        for p in (raw_app.get("confirm_phrases") or []) + (raw_app.get("cancel_phrases") or []):
            extra_phrases.append("yes" if p is True else ("no" if p is False else str(p).lower()))
        if self.config.enable_audio:
            try:
                discovered_apps = discover_installed_apps(include_open_windows=True, max_apps=150)
                for app_name in discovered_apps:
                    extra_phrases.append(f"open {app_name}")
                    extra_phrases.append(f"launch {app_name}")
                if discovered_apps:
                    logger.info("Injected %d dynamic apps into Vosk command grammar.", len(discovered_apps))
            except Exception as exc:
                logger.debug("Dynamic app discovery skipped: %s", exc)
        self._intent_parser = VoskIntentParser(
            model_path=Path(self.config.vosk_model_path),
            min_confidence=self.config.min_command_confidence,
            custom_grammar=raw_audio.get("command_grammar") or None,
            extra_phrases=extra_phrases or None,
        )
        self._dictation_engine = DictationEngine(
            model_size=self.config.whisper_model_size,
            device=self.config.whisper_device,
            compute_type=self.config.whisper_compute_type,
            language=self.config.whisper_language,
            download_root=self.config.whisper_cache_dir,
            min_confidence=self.config.min_dictation_confidence,
        )
        self._mode_ctrl = ModeController(
            default_mode=AudioMode.IDLE,
            command_timeout_sec=self.config.command_timeout_sec,
            dictation_timeout_sec=self.config.dictation_timeout_sec,
            on_mode_change=self._on_mode_change,
            triggers=_build_mode_triggers(raw_audio),
        )

        # Fusion + app control
        self._fusion = FusionEngine(suppression_sec=self.config.audio_suppression_sec)
        registry = AppProfileRegistry(profiles_config=raw_app.get("profiles"))
        executor = OSActionExecutor(
            registry=registry,
            scroll_speed_factor=self.config.scroll_speed_factor,
            dry_run=self.config.dry_run,
        )
        self.gate = ConfirmationGate(
            executor=executor,
            registry=registry,
            confirm_timeout_sec=self.config.confirm_timeout_sec,
            on_state_change=self._on_gate_state_change,
            always_confirm=raw_app.get("always_confirm_actions"),
            confirm_phrases=raw_app.get("confirm_phrases"),
            cancel_phrases=raw_app.get("cancel_phrases"),
        )

        # Evaluation
        self.harness: Optional[EvaluationHarness] = None
        if self.config.enable_evaluation:
            self.harness = EvaluationHarness(log_path=self.config.eval_log_path)

        # Thread handles & active modality tracking
        self._vision_thread: Optional[threading.Thread] = None
        self._audio_thread: Optional[threading.Thread] = None
        self._last_frame_bgr = None
        self._frame_lock = threading.Lock()
        self.vision_active: bool = False
        self.audio_active: bool = False
        self.on_vision_update = None
        self.on_audio_mode_update = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start available worker threads with graceful degradation."""
        self._stop_event.clear()

        if self.config.enable_vision:
            if not self._extractor.is_ready:
                self._extractor.reopen()
            cam_ok = self._capture.start()
            if cam_ok and self._extractor.is_ready:
                self.vision_active = True
                self._vision_thread = threading.Thread(
                    target=self._vision_loop, daemon=True, name="vision"
                )
                self._vision_thread.start()
            else:
                self._capture.release()
                logger.warning(
                    "Vision pipeline disabled (camera_ok=%s, landmarker_ready=%s); "
                    "degrading to audio-only mode if audio is available.",
                    cam_ok,
                    self._extractor.is_ready,
                )

        if self.config.enable_audio:
            self._vad_pipeline.start()
            if self._vad_pipeline.is_available:
                self.audio_active = True
                self._dictation_engine.start()
                self._audio_thread = threading.Thread(
                    target=self._audio_loop, daemon=True, name="audio"
                )
                self._audio_thread.start()
            else:
                self._vad_pipeline.stop()
                logger.warning("Audio unavailable; degrading to gesture-only mode.")

        if not self.vision_active and not self.audio_active:
            self.stop()
            raise RuntimeError(
                "Startup aborted: neither vision nor audio pipeline could start."
            )

        logger.info(
            "ThreadCoordinator started (vision=%s, audio=%s, dry_run=%s).",
            self.vision_active,
            self.audio_active,
            self.config.dry_run,
        )

    def stop(self) -> None:
        """Signal all threads to stop and release all hardware resources."""
        self._stop_event.set()
        self.vision_active = False
        self.audio_active = False
        # Join worker threads before closing MediaPipe/capture to prevent C++ use-after-free
        if self._vision_thread and self._vision_thread.is_alive():
            self._vision_thread.join(timeout=3.0)
        if self._audio_thread and self._audio_thread.is_alive():
            self._audio_thread.join(timeout=3.0)
        self._extractor.close()
        self._capture.release()
        self._vad_pipeline.stop()
        self._dictation_engine.stop()
        if self.harness:
            self.harness.close()
        logger.info("ThreadCoordinator stopped cleanly.")

    # ------------------------------------------------------------------
    # Output queue
    # ------------------------------------------------------------------

    def get_intent(self, timeout: float = 0.01) -> Optional[FusedIntent]:
        """Dequeue the next FusedIntent for the main loop."""
        try:
            return self._output.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_last_frame(self):
        """Return the latest BGR frame for the debug window (thread-safe)."""
        with self._frame_lock:
            return self._last_frame_bgr

    @property
    def audio_level(self) -> float:
        """Latest live microphone VU level in [0.0, 1.0]."""
        return self._vad_pipeline.audio_level

    # ------------------------------------------------------------------
    # Vision thread
    # ------------------------------------------------------------------

    def _vision_loop(self) -> None:
        consecutive_failures = 0
        while not self._stop_event.is_set():
            try:
                t0 = time.monotonic()
                frame = self._capture.read_frame()
                if frame is None:
                    consecutive_failures += 1
                    if consecutive_failures == self.config.reconnect_after_failures:
                        logger.warning(
                            "Webcam read failed %d times; attempting reconnect.",
                            consecutive_failures,
                        )
                    if consecutive_failures >= self.config.reconnect_after_failures:
                        time.sleep(self.config.reconnect_interval_sec)
                        if self._capture.reconnect():
                            consecutive_failures = 0
                            logger.info("Webcam reconnected successfully.")
                    continue

                consecutive_failures = 0
                landmarks = self._extractor.extract(frame.rgb)
                display = frame.bgr.copy()

                if landmarks is not None:
                    prediction = self._classifier.predict(
                        landmarks, brightness=frame.brightness
                    )
                    if prediction.confidence < self.config.min_gesture_confidence:
                        prediction.gesture = GestureType.NONE

                    action = self._activation_ctrl.process(prediction)
                    intent = self._fusion.process_vision(action)
                    if self.on_vision_update is not None:
                        self.on_vision_update(
                            action.active, prediction.gesture.value, action.hold_progress
                        )

                    self._extractor.draw_landmarks(display, landmarks)
                    self._annotate_frame(
                        display,
                        action,
                        prediction.gesture.value,
                        frame.brightness,
                        landmarks.pixels[0] if landmarks.pixels else None,
                    )

                    if intent.intent_type != IntentType.NONE:
                        self._emit(intent, t0)
                else:
                    cv2.putText(
                        display,
                        "No hand detected",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 0, 255),
                        2,
                    )

                fps = 1.0 / max(time.monotonic() - t0, 1e-4)
                cv2.putText(
                    display,
                    f"FPS: {fps:.1f}",
                    (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (200, 200, 200),
                    1,
                )

                with self._frame_lock:
                    self._last_frame_bgr = display
            except Exception as exc:
                logger.error("Unexpected error in vision loop: %s", exc, exc_info=True)
                time.sleep(0.1)

    # ------------------------------------------------------------------
    # Audio thread
    # ------------------------------------------------------------------

    def _audio_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._mode_ctrl.tick()
                self._drain_dictation_results()

                segment = self._vad_pipeline.get_segment(timeout=0.05)
                if segment is None:
                    continue

                mode = self._mode_ctrl.mode
                t0 = time.monotonic()

                if mode == AudioMode.COMMAND:
                    self._mode_ctrl.touch()
                    cmd_intent = self._intent_parser.parse(segment)
                    if cmd_intent.raw_text:
                        logger.info(
                            "Voice command heard: %r -> %s",
                            cmd_intent.raw_text,
                            cmd_intent.action.value,
                        )
                    if not self.gate.process_voice_input(cmd_intent.raw_text):
                        if not self._mode_ctrl.process_transcript(cmd_intent.raw_text):
                            fused = self._fusion.process_audio_command(cmd_intent)
                            self._emit(fused, t0)

                elif mode == AudioMode.DICTATION:
                    self._mode_ctrl.touch()
                    self._dictation_engine.enqueue(segment)
                    result = self._dictation_engine.get_result(timeout=0.2)
                    if result is not None:
                        self._handle_dictation_result(result, t0)

                else:
                    transcript = self._intent_parser.transcribe(segment)
                    if transcript:
                        logger.info("Voice idle heard: %r", transcript)
                    if not self.gate.process_voice_input(transcript):
                        self._mode_ctrl.process_transcript(transcript)
            except Exception as exc:
                logger.error("Unexpected error in audio loop: %s", exc, exc_info=True)
                time.sleep(0.1)

    def _drain_dictation_results(self) -> None:
        """Process any completed async dictation results without blocking VAD."""
        while True:
            result = self._dictation_engine.get_result(timeout=0.0)
            if result is None:
                break
            self._handle_dictation_result(result, time.monotonic())

    def _handle_dictation_result(self, result, t0: float) -> None:
        if not result or not getattr(result, "text", None) or not result.text.strip():
            if result is not None:
                logger.info(
                    "Voice dictation heard no intelligible speech (%.2fs).",
                    getattr(result, "duration_sec", 0.0),
                )
            return
        if self._mode_ctrl.mode != AudioMode.DICTATION:
            return
        # Always allow mode triggers and gate confirm/cancel down to moderate confidence
        if result.confidence >= 0.25:
            if self.gate.process_voice_input(result.text):
                return
            if self._mode_ctrl.process_transcript(result.text):
                return
        if result.confidence < self.config.min_dictation_confidence:
            logger.info(
                "Low-confidence dictation dropped (%.2f < %.2f): %r",
                result.confidence,
                self.config.min_dictation_confidence,
                result.text,
            )
            return
        logger.info(
            "Voice dictation heard: %r (conf=%.2f)",
            result.text,
            result.confidence,
        )
        fused = self._fusion.process_dictation(
            result.text, confidence=result.confidence
        )
        self._emit(fused, t0)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _emit(self, intent: FusedIntent, t0: float) -> None:
        """Push a FusedIntent onto the output queue and log latency."""
        if self.harness:
            self.harness.record_latency(
                intent_type=intent.intent_type.value,
                latency_ms=(time.monotonic() - t0) * 1000,
                source=intent.source.value,
            )
        try:
            self._output.put_nowait(intent)
        except queue.Full:
            logger.warning("Intent output queue full; dropping %s.", intent.intent_type.value)

    def _on_mode_change(self, old: AudioMode, new: AudioMode) -> None:
        if self.on_audio_mode_update is not None:
            self.on_audio_mode_update(new.value)
        fi = self._fusion.set_audio_mode(new)
        try:
            self._output.put_nowait(fi)
        except queue.Full:
            pass

    def _on_gate_state_change(self, state, intent) -> None:
        pass

    @staticmethod
    def _annotate_frame(
        frame, action, gesture_name: str, brightness: float, anchor_px=None
    ) -> None:
        """Draw activation state, gesture label, and hold progress ring onto the display frame."""
        status = "ACTIVE" if action.active else "INACTIVE (Hold Open Palm)"
        color = (0, 220, 0) if action.active else (0, 140, 255)
        cv2.putText(
            frame,
            f"State: {status} | Gesture: {gesture_name}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            color,
            2,
        )
        cv2.putText(
            frame,
            f"Brightness: {brightness:.0f}",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (200, 200, 200),
            1,
        )
        if 0.0 < action.hold_progress < 1.0 and anchor_px is not None:
            ring_color = (0, 220, 0) if not action.active else (0, 100, 255)
            cv2.ellipse(
                frame,
                anchor_px,
                (28, 28),
                -90,
                0,
                int(360 * action.hold_progress),
                ring_color,
                4,
            )
