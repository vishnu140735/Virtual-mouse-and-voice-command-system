"""M5: Audio Capture and Voice Activity Detection (VAD) Module.

Uses sounddevice for low-latency microphone capture and an energy-based
VAD with adaptive noise floor to detect speech segments.
"""

from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np
import sounddevice as sd

from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class AudioChunk:
    """A short block of mono PCM audio as a float32 numpy array."""

    samples: np.ndarray      # shape: (n_samples,), float32 in [-1, 1]
    sample_rate: int
    timestamp: float         # monotonic clock at capture time


@dataclass
class SpeechSegment:
    """A complete VAD-detected speech segment ready for recognition."""

    samples: np.ndarray      # concatenated float32 PCM
    sample_rate: int
    start_time: float
    end_time: float
    duration_sec: float = field(init=False)

    def __post_init__(self) -> None:
        self.duration_sec = self.end_time - self.start_time


def normalize_speech_samples(
    samples: np.ndarray,
    target_peak: float = 0.35,
    max_gain: float = 20.0,
) -> np.ndarray:
    """Gently boost quiet speech waveforms without amplifying digital silence."""
    if samples.size == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples ** 2)))
    if rms < 1e-4 or peak < 1e-4 or peak >= target_peak:
        return samples
    gain = min(max_gain, target_peak / peak)
    return np.clip(samples * gain, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Adaptive Energy VAD
# ---------------------------------------------------------------------------

class AdaptiveEnergyVAD:
    """Energy-based VAD with adaptive noise floor tracking.

    Adapts to background noise level in real time so it works in both
    quiet offices and noisy environments without manual calibration.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        speech_threshold_factor: float = 2.8,
        noise_adapt_rate: float = 0.02,
        min_speech_frames: int = 6,     # 120 ms minimum speech
        max_silence_frames: int = 25,   # 500 ms trailing silence before cut
        min_noise_floor: float = 0.0003,
        pre_roll_frames: int = 10,      # 200 ms lead-in preserved before onset
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.speech_threshold_factor = speech_threshold_factor
        self.noise_adapt_rate = noise_adapt_rate
        self.min_speech_frames = min_speech_frames
        self.max_silence_frames = max_silence_frames
        self.min_noise_floor = min_noise_floor
        self.pre_roll_frames = pre_roll_frames

        # State
        self._noise_floor: float = 0.005
        self._speech_frames: int = 0
        self._silence_frames: int = 0
        self._is_speaking: bool = False
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(0, pre_roll_frames))
        self._onset_buffer: List[np.ndarray] = []
        self._segment_buffer: List[np.ndarray] = []
        self._segment_start: float = 0.0

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @property
    def noise_floor(self) -> float:
        return self._noise_floor

    def _frame_energy(self, samples: np.ndarray) -> float:
        return float(np.sqrt(np.mean(samples ** 2)))  # RMS energy

    def process_chunk(
        self, chunk: AudioChunk
    ) -> Optional[SpeechSegment]:
        """Feed an audio chunk into the VAD.

        Returns a complete SpeechSegment when speech ends, else None.
        """
        samples = chunk.samples
        n_frames = len(samples) // self.frame_samples
        completed_segment: Optional[SpeechSegment] = None

        for i in range(n_frames):
            frame = samples[i * self.frame_samples: (i + 1) * self.frame_samples]
            energy = self._frame_energy(frame)

            threshold = max(self._noise_floor * self.speech_threshold_factor,
                            self.min_noise_floor)
            is_speech_frame = energy > threshold

            if is_speech_frame:
                self._speech_frames += 1
                self._silence_frames = 0
                if not self._is_speaking:
                    self._onset_buffer.append(frame)
                    if self._speech_frames >= self.min_speech_frames:
                        self._is_speaking = True
                        self._segment_start = chunk.timestamp
                        self._segment_buffer = list(self._pre_roll) + self._onset_buffer
                        self._pre_roll.clear()
                        self._onset_buffer = []
                else:
                    self._segment_buffer.append(frame)
            else:
                # Adapt noise floor during silence
                self._noise_floor = (
                    (1 - self.noise_adapt_rate) * self._noise_floor
                    + self.noise_adapt_rate * max(energy, self.min_noise_floor)
                )
                if self._is_speaking:
                    self._silence_frames += 1
                    self._segment_buffer.append(frame)   # include trailing silence
                    if self._silence_frames >= self.max_silence_frames:
                        # End of speech segment
                        segment_samples = np.concatenate(self._segment_buffer)
                        completed_segment = SpeechSegment(
                            samples=segment_samples,
                            sample_rate=self.sample_rate,
                            start_time=self._segment_start,
                            end_time=chunk.timestamp,
                        )
                        self._is_speaking = False
                        self._speech_frames = 0
                        self._silence_frames = 0
                        self._segment_buffer = []
                else:
                    if self._onset_buffer:
                        self._pre_roll.extend(self._onset_buffer)
                        self._onset_buffer = []
                    self._pre_roll.append(frame)
                    self._speech_frames = max(0, self._speech_frames - 1)

        return completed_segment

    def reset(self) -> None:
        """Reset VAD state without resetting learned noise floor."""
        self._speech_frames = 0
        self._silence_frames = 0
        self._is_speaking = False
        self._pre_roll.clear()
        self._onset_buffer = []
        self._segment_buffer = []


# ---------------------------------------------------------------------------
# Neural VAD: Silero VAD v5 (ONNX Runtime)
# ---------------------------------------------------------------------------

def _resolve_silero_model_path(preferred: Optional[Path | str] = None) -> Optional[Path]:
    """Locate silero_vad.onnx in explicit path, local models/, or %APPDATA%."""
    appdata = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    candidates = []
    if preferred is not None:
        candidates.append(Path(preferred))
    candidates.extend([
        Path(__file__).parent.parent / "models" / "silero_vad.onnx",
        appdata / "VirtualMouse" / "models" / "silero_vad.onnx",
    ])
    for cand in candidates:
        try:
            if cand.exists() and cand.is_file():
                return cand
        except OSError:
            continue
    return None


class SileroOnnxVAD:
    """Neural Voice Activity Detector powered by Silero VAD v5 ONNX."""

    def __init__(
        self,
        sample_rate: int = 16000,
        speech_prob_threshold: float = 0.45,
        min_speech_chunks: int = 3,
        max_silence_chunks: int = 15,
        pre_roll_chunks: int = 6,
        model_path: Optional[Path | str] = None,
    ) -> None:
        self.sample_rate = 16000 if sample_rate not in (8000, 16000) else sample_rate
        self.speech_prob_threshold = speech_prob_threshold
        self.min_speech_chunks = min_speech_chunks
        self.max_silence_chunks = max_silence_chunks
        self.pre_roll_chunks = pre_roll_chunks

        self._window_samples = 512 if self.sample_rate == 16000 else 256
        self._context_samples = 64 if self.sample_rate == 16000 else 32
        self._session = None
        self._is_ready = False
        self._last_probability: float = 0.0

        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(self._context_samples, dtype=np.float32)
        self._sr_tensor = np.array(self.sample_rate, dtype=np.int64)
        self._pending = np.empty(0, dtype=np.float32)

        self._speech_chunks = 0
        self._silence_chunks = 0
        self._is_speaking = False
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(0, pre_roll_chunks))
        self._onset_buffer: List[np.ndarray] = []
        self._segment_buffer: List[np.ndarray] = []
        self._segment_start: float = 0.0

        self._load_session(model_path)

    def _load_session(self, model_path: Optional[Path | str]) -> None:
        resolved = _resolve_silero_model_path(model_path)
        if resolved is None:
            logger.info("Silero VAD ONNX model not found; energy VAD fallback will be used.")
            return
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(str(resolved), sess_options=opts)
            self._is_ready = True
            logger.info("Initialized Silero ONNX VAD (%s).", resolved)
        except Exception as exc:
            logger.warning("Could not initialize Silero ONNX VAD (%s); using energy fallback.", exc)
            self._session = None
            self._is_ready = False

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @property
    def last_probability(self) -> float:
        return self._last_probability

    def _infer_window_prob(self, window: np.ndarray) -> float:
        """Score a 512-sample (32 ms) speech frame with Silero v5 ONNX."""
        if not self._is_ready or self._session is None:
            return 0.0
        inp = np.concatenate([self._context, window]).astype(np.float32)[None, :]
        self._context = window[-self._context_samples :].copy()
        out, next_state = self._session.run(
            None,
            {"input": inp, "state": self._state, "sr": self._sr_tensor},
        )
        self._state = next_state
        prob = float(out[0][0])
        self._last_probability = prob
        return prob

    def process_chunk(self, chunk: AudioChunk) -> Optional[SpeechSegment]:
        """Buffer incoming AudioChunk samples, run Silero ONNX windows, emit SpeechSegment."""
        if not self._is_ready or chunk.samples.size == 0:
            return None

        self._pending = np.concatenate([self._pending, chunk.samples.astype(np.float32)])
        completed_segment: Optional[SpeechSegment] = None

        while len(self._pending) >= self._window_samples:
            window = self._pending[: self._window_samples]
            self._pending = self._pending[self._window_samples :]

            prob = self._infer_window_prob(window)
            is_speech = prob >= self.speech_prob_threshold

            if is_speech:
                self._speech_chunks += 1
                self._silence_chunks = 0
                if not self._is_speaking:
                    self._onset_buffer.append(window)
                    if self._speech_chunks >= self.min_speech_chunks:
                        self._is_speaking = True
                        self._segment_start = chunk.timestamp
                        self._segment_buffer = list(self._pre_roll) + self._onset_buffer
                        self._pre_roll.clear()
                        self._onset_buffer = []
                else:
                    self._segment_buffer.append(window)
            else:
                if self._is_speaking:
                    self._silence_chunks += 1
                    self._segment_buffer.append(window)
                    if self._silence_chunks >= self.max_silence_chunks:
                        completed_segment = SpeechSegment(
                            samples=np.concatenate(self._segment_buffer),
                            sample_rate=self.sample_rate,
                            start_time=self._segment_start,
                            end_time=chunk.timestamp,
                        )
                        self._is_speaking = False
                        self._speech_chunks = 0
                        self._silence_chunks = 0
                        self._segment_buffer = []
                else:
                    if self._onset_buffer:
                        self._pre_roll.extend(self._onset_buffer)
                        self._onset_buffer = []
                    self._pre_roll.append(window)
                    self._speech_chunks = max(0, self._speech_chunks - 1)

        return completed_segment

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(self._context_samples, dtype=np.float32)
        self._pending = np.empty(0, dtype=np.float32)
        self._speech_chunks = 0
        self._silence_chunks = 0
        self._is_speaking = False
        self._pre_roll.clear()
        self._onset_buffer = []
        self._segment_buffer = []


# ---------------------------------------------------------------------------
# Audio Capture Thread
# ---------------------------------------------------------------------------

class AudioCaptureModule:
    """Microphone capture via sounddevice with thread-safe output queue.

    Pushes AudioChunk objects onto a queue for downstream VAD/recognition.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        block_ms: int = 20,
        device: Optional[int] = None,
        on_chunk: Optional[Callable[[AudioChunk], None]] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_frames = int(sample_rate * block_ms / 1000)
        self.device = device
        self.on_chunk = on_chunk

        self._queue: queue.Queue[AudioChunk] = queue.Queue(maxsize=200)
        self._stream: Optional[sd.InputStream] = None
        self._running = False
        self._available = False
        self._stream_error_logged = False

    @property
    def is_available(self) -> bool:
        return self._available

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info,
        status: sd.CallbackFlags,
    ) -> None:
        if status and not self._stream_error_logged:
            logger.warning("Audio stream status flag: %s", status)
            self._stream_error_logged = True
        mono = indata[:, 0].copy() if self.channels == 1 else indata.copy()
        chunk = AudioChunk(
            samples=mono.astype(np.float32),
            sample_rate=self.sample_rate,
            timestamp=time.monotonic(),
        )
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            pass  # Drop oldest implicitly by not blocking

        if self.on_chunk:
            self.on_chunk(chunk)

    def start(self) -> bool:
        """Open microphone stream and begin capture. Returns False if mic unavailable."""
        self._running = True
        self._stream_error_logged = False
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                blocksize=self.block_frames,
                device=self.device,
                callback=self._callback,
                latency="low",
            )
            self._stream.start()
            self._available = True
            logger.info("Microphone stream started (%d Hz).", self.sample_rate)
            return True
        except Exception as exc:
            logger.warning("Microphone unavailable (%s); continuing without audio.", exc)
            self._stream = None
            self._running = False
            self._available = False
            return False

    def stop(self) -> None:
        """Stop capture and close stream."""
        self._running = False
        self._available = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                logger.warning("Error closing microphone stream: %s", exc)
            finally:
                self._stream = None

    def get_chunk(self, timeout: float = 0.1) -> Optional[AudioChunk]:
        """Non-blocking dequeue of the next audio chunk."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def __enter__(self) -> "AudioCaptureModule":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# VAD Pipeline: combines capture + VAD into a speech-segment generator
# ---------------------------------------------------------------------------

class VADPipeline:
    """Runs AudioCaptureModule + AdaptiveEnergyVAD in a background thread.

    Call .start() and then iterate .speech_segments to get SpeechSegment
    objects as they are detected.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        device: Optional[int] = None,
        vad_kwargs: Optional[dict] = None,
        silero_model_path: Optional[Path | str] = None,
    ) -> None:
        cfg = dict(vad_kwargs or {})
        use_neural = bool(cfg.pop("use_neural_vad", True))
        prob_thresh = float(cfg.pop("speech_prob_threshold", 0.45))
        self.mic_gain: float = max(0.5, float(cfg.pop("mic_gain", 1.0)))

        self._capture = AudioCaptureModule(sample_rate=sample_rate, device=device)
        self._energy_vad = AdaptiveEnergyVAD(sample_rate=sample_rate, **cfg)
        self._neural_vad: Optional[SileroOnnxVAD] = (
            SileroOnnxVAD(
                sample_rate=sample_rate,
                speech_prob_threshold=prob_thresh,
                model_path=silero_model_path,
            )
            if use_neural
            else None
        )
        self._vad = (
            self._neural_vad
            if (self._neural_vad is not None and self._neural_vad.is_ready)
            else self._energy_vad
        )
        self._segments: queue.Queue[SpeechSegment] = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._audio_level: float = 0.0
        self._speech_prob: float = 0.0

    @property
    def is_available(self) -> bool:
        return self._capture.is_available

    @property
    def is_neural(self) -> bool:
        return self._vad is self._neural_vad

    @property
    def audio_level(self) -> float:
        """Normalized live microphone VU level in [0.0, 1.0]."""
        return self._audio_level

    @property
    def speech_prob(self) -> float:
        """Latest speech probability (Silero) or 1.0/0.0 speaking indicator."""
        return self._speech_prob

    def update_vad_settings(
        self,
        mic_gain: Optional[float] = None,
        speech_prob_threshold: Optional[float] = None,
        speech_threshold_factor: Optional[float] = None,
    ) -> None:
        """Apply live calibrated mic gain and threshold updates."""
        if mic_gain is not None:
            self.mic_gain = max(0.5, min(20.0, float(mic_gain)))
        if speech_prob_threshold is not None and self._neural_vad is not None:
            self._neural_vad.speech_prob_threshold = max(0.1, min(0.95, float(speech_prob_threshold)))
        if speech_threshold_factor is not None:
            self._energy_vad.speech_threshold_factor = max(1.5, min(8.0, float(speech_threshold_factor)))

    def _run(self) -> None:
        started = self._capture.start()
        self._ready_event.set()
        if not started:
            logger.warning("VADPipeline degraded: microphone stream could not start.")
            return
        try:
            while not self._stop_event.is_set():
                chunk = self._capture.get_chunk(timeout=0.05)
                if chunk is None:
                    continue
                if self.mic_gain != 1.0:
                    scaled = np.clip(chunk.samples * self.mic_gain, -1.0, 1.0).astype(np.float32)
                    chunk = AudioChunk(
                        samples=scaled,
                        sample_rate=chunk.sample_rate,
                        timestamp=chunk.timestamp,
                    )
                rms = float(np.sqrt(np.mean(chunk.samples ** 2)))
                inst_level = min(1.0, rms * 12.0)
                self._audio_level = 0.65 * self._audio_level + 0.35 * inst_level
                segment = self._vad.process_chunk(chunk)
                if self.is_neural:
                    self._speech_prob = float(self._neural_vad.last_probability)
                else:
                    self._speech_prob = 1.0 if self._vad.is_speaking else 0.0
                if segment is not None:
                    self._segments.put(segment)
        except Exception as exc:
            logger.error("VADPipeline error (%s); stopping audio capture.", exc, exc_info=True)
        finally:
            self._capture.stop()

    def start(self, wait_timeout: float = 1.5) -> None:
        self._stop_event.clear()
        self._ready_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="vad-pipeline")
        self._thread.start()
        self._ready_event.wait(timeout=wait_timeout)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def get_segment(self, timeout: float = 0.1) -> Optional[SpeechSegment]:
        """Dequeue the next completed speech segment, or None if none ready."""
        try:
            return self._segments.get(timeout=timeout)
        except queue.Empty:
            return None
