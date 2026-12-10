"""YAML configuration loader with deep-merged sane defaults."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"

DEFAULT_CONFIG: Dict[str, Any] = {
    "logging": {
        "level": "INFO",
        "log_file": "logs/virtual_mouse.log",
        "max_bytes": 5 * 1024 * 1024,
        "backup_count": 3,
    },
    "models": {
        "hand_landmarker_path": "models/hand_landmarker.task",
        "vosk_model_path": "models/vosk-model-small-en-us-0.15",
        "whisper_model_size": "tiny",
        "whisper_device": "cpu",
        "whisper_compute_type": "int8",
        "whisper_language": "en",
        "whisper_cache_dir": "models/whisper",
        "silero_vad_path": "models/silero_vad.onnx",
    },
    "vision": {
        "camera_index": 0,
        "frame_width": 640,
        "frame_height": 480,
        "mirror": True,
        "min_detection_confidence": 0.7,
        "min_tracking_confidence": 0.7,
        "base_pinch_ratio": 0.35,
        "base_two_finger_ratio": 0.38,
        "drag_hold_sec": 0.35,
        "min_gesture_confidence": 0.60,
        "frame_margin": 0.15,
        "activate_hold_sec": 0.5,
        "deactivate_hold_sec": 0.5,
        "click_cooldown_sec": 0.35,
        "cursor_smoothing": 0.35,
        "cursor_deadzone_px": 3,
        "adaptive_1euro": True,
        "one_euro_min_cutoff": 1.2,
        "one_euro_beta": 0.015,
        "pinch_stabilize": True,
        "reconnect_after_failures": 15,
        "reconnect_interval_sec": 2.0,
    },
    "audio": {
        "enabled": True,
        "sample_rate": 16000,
        "channels": 1,
        "block_ms": 20,
        "device": None,
        "vad": {
            "use_neural_vad": True,
            "speech_prob_threshold": 0.45,
            "mic_gain": 1.0,
            "frame_ms": 20,
            "speech_threshold_factor": 2.8,
            "noise_adapt_rate": 0.02,
            "min_speech_frames": 6,
            "max_silence_frames": 25,
            "min_noise_floor": 0.0003,
        },
        "command_timeout_sec": 8.0,
        "dictation_timeout_sec": 20.0,
        "min_command_confidence": 0.60,
        "min_dictation_confidence": 0.40,
        "mode_triggers": {
            "command": ["command mode", "command", "hey mouse"],
            "dictation": ["type mode", "dictation mode", "dictation", "start typing", "type"],
            "idle": ["stop listening", "sleep", "pause mouse", "idle"],
        },
        "command_grammar": [],
    },
    "fusion": {
        "audio_command_suppression_sec": 0.20,
    },
    "app_control": {
        "scroll_speed_factor": 1.0,
        "confirm_timeout_sec": 4.0,
        "always_confirm_actions": ["close_window", "send", "delete"],
        "confirm_phrases": ["yes", "confirm", "do it", "proceed", "ok", "yeah", "yep"],
        "cancel_phrases": ["no", "cancel", "stop", "abort", "nope", "never mind"],
        "profiles": {},
    },
    "hotkeys": {
        "quit_keys": ["q", "esc"],
    },
    "evaluation": {
        "enabled": True,
        "log_path": "logs/eval.jsonl",
    },
    "display": {
        "show_debug_window": True,
        "show_hud": True,
        "hud_opacity": 0.88,
        "hud_position": "top-right",
        "audio_feedback": True,
    },
    "deployment": {
        "autostart_on_login": False,
        "check_updates_on_startup": True,
        "github_repo": "",
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override into a copy of base."""
    result = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result


def load_config(config_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load YAML configuration, falling back to DEFAULT_CONFIG on missing/invalid file."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        logger.warning("Config file not found at %s; using built-in defaults.", path)
        return copy.deepcopy(DEFAULT_CONFIG)

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw is None:
            logger.warning("Config file %s is empty; using built-in defaults.", path)
            return copy.deepcopy(DEFAULT_CONFIG)
        if not isinstance(raw, dict):
            logger.error("Config file %s must define a YAML mapping; using defaults.", path)
            return copy.deepcopy(DEFAULT_CONFIG)
        merged = _deep_merge(DEFAULT_CONFIG, raw)
        logger.info("Loaded configuration from %s.", path)
        return merged
    except Exception as exc:
        logger.error("Failed to parse config file %s (%s); using built-in defaults.", path, exc)
        return copy.deepcopy(DEFAULT_CONFIG)


def save_config(
    config: Dict[str, Any],
    config_path: Optional[Path | str] = None,
) -> Path:
    """Persist configuration dictionary back to YAML cleanly."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    logger.info("Saved configuration to %s.", path)
    return path
