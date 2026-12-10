"""M5: Audio Capture and Voice Activity Detection (VAD) Module.

Uses sounddevice for low-latency microphone capture and an energy-based
VAD with adaptive noise floor to detect speech segments.
"""

from __future__ import annotations

from collections import deque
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
    ) -> None:
        self._capture = AudioCaptureModule(sample_rate=sample_rate, device=device)
        self._vad = AdaptiveEnergyVAD(sample_rate=sample_rate, **(vad_kwargs or {}))
        self._segments: queue.Queue[SpeechSegment] = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()

    @property
    def is_available(self) -> bool:
        return self._capture.is_available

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
                segment = self._vad.process_chunk(chunk)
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
