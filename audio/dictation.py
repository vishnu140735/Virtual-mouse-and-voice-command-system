"""M8: High-accuracy Dictation Engine using faster-whisper.

Transcribes longer SpeechSegments in DICTATION mode.
Runs the Whisper-tiny model fully offline via CTranslate2.

Model download (first run, ~40 MB):
  python -c "from audio.dictation import DictationEngine; DictationEngine().warmup()"

The engine runs synchronously in a worker thread so it never blocks
the main event loop. Results are pushed onto a callback or queue.
"""

from __future__ import annotations

import math
import os
import queue
import tempfile
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)

try:
    from faster_whisper import WhisperModel
    _WHISPER_AVAILABLE = True
except ImportError:
    _WHISPER_AVAILABLE = False

from audio.capture_vad import SpeechSegment, normalize_speech_samples


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class DictationResult:
    """Output of the dictation engine for a single speech segment."""
    text: str
    language: str
    confidence: float          # mean segment log-prob converted to [0, 1]
    duration_sec: float
    segment_id: int


# ---------------------------------------------------------------------------
# Dictation Engine
# ---------------------------------------------------------------------------

class DictationEngine:
    """faster-whisper based offline dictation engine.

    Uses the 'tiny' model by default for ≤500 ms latency on most laptops.
    Set model_size='base' or 'small' for higher accuracy at the cost of speed.
    """

    def __init__(
        self,
        model_size: str = "tiny",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "en",
        num_workers: int = 1,
        download_root: Optional[str] = None,
        min_confidence: float = 0.40,
        on_result: Optional[Callable[[DictationResult], None]] = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.download_root = download_root
        self.min_confidence = min_confidence
        self.on_result = on_result

        self._model: Optional[WhisperModel] = None
        self._load_attempted: bool = False   # don't retry after a failed download
        self._segment_id = 0
        self._queue: queue.Queue[SpeechSegment] = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._results: queue.Queue[DictationResult] = queue.Queue()

    # ------------------------------------------------------------------
    # Model management
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_download_root(preferred: Optional[str], model_size: str) -> Optional[str]:
        try:
            if preferred and Path(preferred).exists() and any(Path(preferred).iterdir()):
                return preferred
        except OSError:
            pass
        appdata = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
        alt = appdata / "VirtualMouse" / "models" / f"faster-whisper-{model_size}"
        try:
            if alt.exists() and any(alt.iterdir()):
                return str(alt)
        except OSError:
            pass
        return preferred

    def _load_model(self) -> None:
        if not _WHISPER_AVAILABLE:
            logger.warning("faster-whisper not installed; dictation unavailable.")
            return
        if self._model is None and not self._load_attempted:
            self._load_attempted = True
            try:
                kwargs = {
                    "device": self.device,
                    "compute_type": self.compute_type,
                }
                resolved_root = self._resolve_download_root(self.download_root, self.model_size)
                if resolved_root:
                    kwargs["download_root"] = resolved_root
                self._model = WhisperModel(self.model_size, **kwargs)
                logger.info("Loaded faster-whisper '%s' model.", self.model_size)
            except Exception as exc:
                logger.warning(
                    "Whisper model '%s' unavailable (%s); dictation degraded.",
                    self.model_size,
                    exc,
                )
                self._model = None

    def warmup(self) -> None:
        """Pre-load the model (triggers download on first run)."""
        self._load_model()

    @property
    def is_ready(self) -> bool:
        return _WHISPER_AVAILABLE and self._model is not None

    # ------------------------------------------------------------------
    # Synchronous transcription
    # ------------------------------------------------------------------

    def transcribe_segment(self, segment: SpeechSegment) -> DictationResult:
        """Transcribe a SpeechSegment synchronously.

        Writes PCM to a temp WAV, runs Whisper, returns DictationResult.
        """
        self._load_model()
        self._segment_id += 1

        if not self.is_ready:
            return DictationResult(
                text="[dictation engine not ready]",
                language="en",
                confidence=0.0,
                duration_sec=segment.duration_sec,
                segment_id=self._segment_id,
            )

        # Write samples to a temporary WAV file for faster-whisper
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            samples = normalize_speech_samples(segment.samples)
            pcm_int16 = (samples * 32767).clip(-32768, 32767).astype(np.int16)
            with wave.open(str(tmp_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(segment.sample_rate)
                wf.writeframes(pcm_int16.tobytes())

            segments_iter, info = self._model.transcribe(
                str(tmp_path),
                language=self.language,
                beam_size=2,
                vad_filter=False,
            )
            texts = []
            log_probs = []
            for seg in segments_iter:
                texts.append(seg.text.strip())
                if hasattr(seg, "avg_logprob"):
                    log_probs.append(seg.avg_logprob)

            full_text = " ".join(texts).strip()
            # Convert avg log-prob to probability in [0, 1]
            if log_probs:
                avg_lp = sum(log_probs) / len(log_probs)
                confidence = float(np.clip(math.exp(avg_lp), 0.0, 1.0))
            else:
                confidence = 0.0

        finally:
            tmp_path.unlink(missing_ok=True)

        return DictationResult(
            text=full_text,
            language=info.language if hasattr(info, "language") else self.language,
            confidence=confidence,
            duration_sec=segment.duration_sec,
            segment_id=self._segment_id,
        )

    # ------------------------------------------------------------------
    # Async worker thread
    # ------------------------------------------------------------------

    def _worker_loop(self) -> None:
        self._load_model()
        while not self._stop_event.is_set():
            try:
                segment = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            result = self.transcribe_segment(segment)
            self._results.put(result)
            if self.on_result:
                self.on_result(result)

    def start(self) -> None:
        """Start background transcription worker."""
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._worker_loop, daemon=True, name="dictation-worker"
        )
        self._worker.start()

    def stop(self) -> None:
        """Stop background worker."""
        self._stop_event.set()
        if self._worker:
            self._worker.join(timeout=5.0)

    def enqueue(self, segment: SpeechSegment) -> None:
        """Submit a segment for async transcription."""
        self._queue.put(segment)

    def get_result(self, timeout: float = 0.1) -> Optional[DictationResult]:
        """Dequeue the next completed dictation result."""
        try:
            return self._results.get(timeout=timeout)
        except queue.Empty:
            return None
