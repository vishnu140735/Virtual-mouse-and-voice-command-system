"""Startup health-check routine verifying camera, microphone, and model files."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import sounddevice as sd

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ComponentStatus:
    """Health check result for a single system component."""

    name: str
    available: bool
    detail: str
    required: bool = False


@dataclass
class HealthReport:
    """Aggregated startup health check report."""

    camera: ComponentStatus
    microphone: ComponentStatus
    hand_landmarker_model: ComponentStatus
    vosk_model: ComponentStatus
    whisper_model: ComponentStatus
    missing_items: List[str] = field(default_factory=list)
    degraded_modes: List[str] = field(default_factory=list)

    @property
    def vision_ready(self) -> bool:
        return self.camera.available and self.hand_landmarker_model.available

    @property
    def audio_ready(self) -> bool:
        return self.microphone.available and (
            self.vosk_model.available or self.whisper_model.available
        )

    @property
    def can_start(self) -> bool:
        """System can start as long as at least one modality is usable (or in degraded mode)."""
        return self.vision_ready or self.audio_ready

    def log_summary(self) -> None:
        """Log all component statuses at INFO/WARNING/ERROR levels."""
        for comp in (
            self.camera,
            self.microphone,
            self.hand_landmarker_model,
            self.vosk_model,
            self.whisper_model,
        ):
            if comp.available:
                logger.info("HealthCheck [OK]      %-22s: %s", comp.name, comp.detail)
            else:
                logger.warning("HealthCheck [MISSING] %-22s: %s", comp.name, comp.detail)

        if self.degraded_modes:
            logger.warning("Degraded operation modes: %s", ", ".join(self.degraded_modes))
        if not self.can_start:
            logger.error(
                "HealthCheck FAILED: neither vision nor audio pipeline is usable. Missing: %s",
                ", ".join(self.missing_items),
            )


def _check_camera(camera_index: int) -> ComponentStatus:
    try:
        cap = cv2.VideoCapture(camera_index)
        if cap is None or not cap.isOpened():
            return ComponentStatus(
                name="webcam",
                available=False,
                detail=f"Camera index {camera_index} could not be opened.",
            )
        ok, _ = cap.read()
        cap.release()
        if not ok:
            return ComponentStatus(
                name="webcam",
                available=False,
                detail=f"Camera index {camera_index} opened but failed to return a frame.",
            )
        return ComponentStatus(
            name="webcam",
            available=True,
            detail=f"Camera index {camera_index} operational.",
        )
    except Exception as exc:
        return ComponentStatus(
            name="webcam",
            available=False,
            detail=f"Camera probe error: {exc}",
        )


def _check_microphone(device: Optional[int] = None, sample_rate: int = 16000) -> ComponentStatus:
    try:
        devices = sd.query_devices()
        input_devices = [d for d in devices if d.get("max_input_channels", 0) > 0]
        if not input_devices:
            return ComponentStatus(
                name="microphone",
                available=False,
                detail="No audio input devices found.",
            )
        if device is not None:
            info = sd.query_devices(device, "input")
            dev_name = info.get("name", str(device))
        else:
            info = sd.query_devices(kind="input")
            dev_name = info.get("name", "default")
        sd.check_input_settings(device=device, samplerate=sample_rate, channels=1)
        return ComponentStatus(
            name="microphone",
            available=True,
            detail=f"Input device ready ({dev_name}).",
        )
    except Exception as exc:
        return ComponentStatus(
            name="microphone",
            available=False,
            detail=f"Microphone unavailable: {exc}",
        )


def _resolve_appdata_models_dir() -> Path:
    appdata = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    return appdata / "VirtualMouse" / "models"


def _check_hand_landmarker(model_path_str: str) -> ComponentStatus:
    try:
        import mediapipe as mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            return ComponentStatus(
                name="mediapipe_hands",
                available=True,
                detail="Using legacy mp.solutions.hands.",
            )
    except Exception as exc:
        return ComponentStatus(
            name="mediapipe_hands",
            available=False,
            detail=f"MediaPipe import failed: {exc}",
        )

    candidates = [
        Path(model_path_str),
        _resolve_appdata_models_dir() / "hand_landmarker.task",
    ]
    for path in candidates:
        try:
            if path.exists() and path.is_file():
                return ComponentStatus(
                    name="mediapipe_hands",
                    available=True,
                    detail=f"Task model found at {path}.",
                )
        except OSError:
            continue
    return ComponentStatus(
        name="mediapipe_hands",
        available=False,
        detail=f"hand_landmarker.task not found (checked {', '.join(str(p) for p in candidates)}).",
    )


def _check_vosk_model(vosk_path_str: str) -> ComponentStatus:
    candidates = [
        Path(vosk_path_str),
        _resolve_appdata_models_dir() / Path(vosk_path_str).name,
    ]
    for path in candidates:
        try:
            if path.exists() and path.is_dir():
                return ComponentStatus(
                    name="vosk_model",
                    available=True,
                    detail=f"Vosk model found at {path}.",
                )
        except OSError:
            continue
    return ComponentStatus(
        name="vosk_model",
        available=False,
        detail=f"Vosk model directory missing (checked {', '.join(str(p) for p in candidates)}).",
    )


def _check_whisper_model(whisper_size: str, whisper_cache_dir: str) -> ComponentStatus:
    try:
        import faster_whisper  # noqa: F401
    except ImportError as exc:
        return ComponentStatus(
            name="whisper_model",
            available=False,
            detail=f"faster-whisper not installed: {exc}",
        )

    candidates = [
        Path(whisper_cache_dir),
        _resolve_appdata_models_dir() / f"faster-whisper-{whisper_size}",
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    for path in candidates:
        try:
            if path.exists() and any(path.iterdir()):
                return ComponentStatus(
                    name="whisper_model",
                    available=True,
                    detail=f"Whisper cache found at {path}.",
                )
        except OSError:
            continue
    return ComponentStatus(
        name="whisper_model",
        available=False,
        detail=f"Whisper model '{whisper_size}' not cached locally yet.",
    )


def run_health_check(
    config: Dict[str, Any],
    enable_audio: bool = True,
    enable_vision: bool = True,
) -> HealthReport:
    """Verify hardware devices and AI model files before launching main loop."""
    vision_cfg = config.get("vision", {})
    audio_cfg = config.get("audio", {})
    models_cfg = config.get("models", {})

    camera_status = (
        _check_camera(int(vision_cfg.get("camera_index", 0)))
        if enable_vision
        else ComponentStatus("webcam", False, "Vision disabled by flag.")
    )
    landmarker_status = (
        _check_hand_landmarker(str(models_cfg.get("hand_landmarker_path", "models/hand_landmarker.task")))
        if enable_vision
        else ComponentStatus("mediapipe_hands", False, "Vision disabled by flag.")
    )

    if enable_audio and audio_cfg.get("enabled", True):
        mic_status = _check_microphone(
            device=audio_cfg.get("device"),
            sample_rate=int(audio_cfg.get("sample_rate", 16000)),
        )
        vosk_status = _check_vosk_model(
            str(models_cfg.get("vosk_model_path", "models/vosk-model-small-en-us-0.15"))
        )
        whisper_status = _check_whisper_model(
            str(models_cfg.get("whisper_model_size", "tiny")),
            str(models_cfg.get("whisper_cache_dir", "models/whisper")),
        )
    else:
        mic_status = ComponentStatus("microphone", False, "Audio disabled.")
        vosk_status = ComponentStatus("vosk_model", False, "Audio disabled.")
        whisper_status = ComponentStatus("whisper_model", False, "Audio disabled.")

    missing: List[str] = []
    degraded: List[str] = []

    if enable_vision and not camera_status.available:
        missing.append(f"webcam ({camera_status.detail})")
    if enable_vision and not landmarker_status.available:
        missing.append(f"mediapipe_hands ({landmarker_status.detail})")
    if enable_audio and audio_cfg.get("enabled", True):
        if not mic_status.available:
            missing.append(f"microphone ({mic_status.detail})")
        if not vosk_status.available:
            missing.append(f"vosk_model ({vosk_status.detail})")
        if not whisper_status.available:
            missing.append(f"whisper_model ({whisper_status.detail})")

    if not (camera_status.available and landmarker_status.available):
        degraded.append("vision-unavailable")
    if not mic_status.available:
        degraded.append("gesture-only (audio disabled/unavailable)")
    elif not vosk_status.available:
        degraded.append("voice-commands-unavailable")
    if mic_status.available and not whisper_status.available:
        degraded.append("dictation-unavailable")

    report = HealthReport(
        camera=camera_status,
        microphone=mic_status,
        hand_landmarker_model=landmarker_status,
        vosk_model=vosk_status,
        whisper_model=whisper_status,
        missing_items=missing,
        degraded_modes=degraded,
    )
    report.log_summary()
    return report
