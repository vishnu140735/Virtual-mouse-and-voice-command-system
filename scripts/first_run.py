"""First-run model downloader.

Downloads offline AI models into %APPDATA%\\VirtualMouse\\models\\:
  1. MediaPipe HandLandmarker task model (~7.5 MB)
  2. Vosk small English model (~40 MB)
  3. faster-whisper tiny model (~40 MB via HuggingFace Hub)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)

APP_DATA = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
MODELS_DIR = APP_DATA / "VirtualMouse" / "models"

HAND_LANDMARKER_NAME = "hand_landmarker.task"
HAND_LANDMARKER_PATH = MODELS_DIR / HAND_LANDMARKER_NAME
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

VOSK_MODEL_NAME = "vosk-model-small-en-us-0.15"
VOSK_MODEL_DIR = MODELS_DIR / VOSK_MODEL_NAME
VOSK_MODEL_URL = (
    "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
)

WHISPER_MODEL_NAME = "faster-whisper-tiny"
WHISPER_MODEL_DIR = MODELS_DIR / WHISPER_MODEL_NAME

SILERO_VAD_NAME = "silero_vad.onnx"
SILERO_VAD_PATH = MODELS_DIR / SILERO_VAD_NAME
SILERO_VAD_URL = (
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
)


def download_hand_landmarker_model(force: bool = False) -> Path:
    """Download MediaPipe hand_landmarker.task if not already present."""
    if HAND_LANDMARKER_PATH.exists() and not force:
        logger.info("HandLandmarker model already present: %s", HAND_LANDMARKER_PATH)
        return HAND_LANDMARKER_PATH

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading HandLandmarker model from %s", HAND_LANDMARKER_URL)
    try:
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, HAND_LANDMARKER_PATH)
        logger.info("HandLandmarker model ready: %s", HAND_LANDMARKER_PATH)
    except Exception as exc:
        logger.error("Could not download HandLandmarker model: %s", exc)
    return HAND_LANDMARKER_PATH


def download_vosk_model(force: bool = False) -> Path:
    """Download and unzip the Vosk small English model."""
    if VOSK_MODEL_DIR.exists() and not force:
        logger.info("Vosk model already present: %s", VOSK_MODEL_DIR)
        return VOSK_MODEL_DIR

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = MODELS_DIR / f"{VOSK_MODEL_NAME}.zip"

    logger.info("Downloading Vosk model from %s", VOSK_MODEL_URL)
    try:
        urllib.request.urlretrieve(VOSK_MODEL_URL, zip_path)
    except Exception as exc:
        logger.error("Could not download Vosk model: %s", exc)
        return VOSK_MODEL_DIR

    logger.info("Extracting Vosk model to %s", MODELS_DIR)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(MODELS_DIR)
    zip_path.unlink(missing_ok=True)
    logger.info("Vosk model ready: %s", VOSK_MODEL_DIR)
    return VOSK_MODEL_DIR


def download_whisper_model(force: bool = False) -> Path:
    """Download the faster-whisper tiny model via HuggingFace Hub."""
    if WHISPER_MODEL_DIR.exists() and not force:
        logger.info("Whisper model already present: %s", WHISPER_MODEL_DIR)
        return WHISPER_MODEL_DIR

    logger.info("Downloading faster-whisper tiny model via HuggingFace Hub...")
    try:
        os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf_cache"))
        from faster_whisper import WhisperModel

        WhisperModel(
            "tiny",
            device="cpu",
            compute_type="int8",
            download_root=str(WHISPER_MODEL_DIR),
        )
        logger.info("Whisper model ready: %s", WHISPER_MODEL_DIR)
    except Exception as exc:
        logger.warning(
            "Could not download Whisper model (%s). Dictation mode will be degraded.",
            exc,
        )

    return WHISPER_MODEL_DIR


def download_silero_vad_model(force: bool = False) -> Path:
    """Download the Silero VAD ONNX model (~2.2 MB) if not already present."""
    if SILERO_VAD_PATH.exists() and not force:
        logger.info("Silero VAD model already present: %s", SILERO_VAD_PATH)
        return SILERO_VAD_PATH

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Silero VAD ONNX model from %s", SILERO_VAD_URL)
    try:
        urllib.request.urlretrieve(SILERO_VAD_URL, SILERO_VAD_PATH)
        logger.info("Silero VAD model ready: %s", SILERO_VAD_PATH)
    except Exception as exc:
        logger.warning("Could not download Silero VAD model (%s); energy VAD fallback active.", exc)
    return SILERO_VAD_PATH


def patch_model_paths() -> None:
    """Write a path config file so runtime modules use the APPDATA model paths."""
    config_dir = APP_DATA / "VirtualMouse"
    config_dir.mkdir(parents=True, exist_ok=True)
    config = config_dir / "model_paths.json"
    config.write_text(
        json.dumps(
            {
                "hand_landmarker_path": str(HAND_LANDMARKER_PATH),
                "vosk_model_path": str(VOSK_MODEL_DIR),
                "whisper_model_path": str(WHISPER_MODEL_DIR),
                "silero_vad_path": str(SILERO_VAD_PATH),
                "models_dir": str(MODELS_DIR),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Model paths written to %s", config)


def run(force: bool = False) -> None:
    logger.info("Starting Virtual Mouse first-run setup (models dir: %s)", MODELS_DIR)
    download_hand_landmarker_model(force=force)
    download_vosk_model(force=force)
    download_whisper_model(force=force)
    download_silero_vad_model(force=force)
    patch_model_paths()
    logger.info("First-run setup complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Virtual Mouse first-run model downloader")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download models even if already present",
    )
    args = parser.parse_args()
    run(force=args.force)
