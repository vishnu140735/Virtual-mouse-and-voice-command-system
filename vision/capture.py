"""M1: Video Capture and Frame Preprocessing Module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class FrameData:
    """Container for a captured and preprocessed video frame."""

    bgr: np.ndarray
    rgb: np.ndarray
    brightness: float
    width: int
    height: int


class VideoCaptureModule:
    """Captures webcam frames, resizes them, and computes ambient brightness."""

    def __init__(
        self,
        camera_index: int = 0,
        frame_width: int = 640,
        frame_height: int = 480,
        mirror: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.mirror = mirror
        self._cap: Optional[cv2.VideoCapture] = None

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def start(self) -> bool:
        """Open the webcam device. Returns True if opened successfully."""
        if self.is_opened:
            return True
        try:
            self._cap = cv2.VideoCapture(self.camera_index)
            if not self._cap or not self._cap.isOpened():
                logger.warning("Webcam at index %d could not be opened.", self.camera_index)
                self._cap = None
                return False
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            logger.info(
                "Webcam %d opened (%dx%d).",
                self.camera_index,
                self.frame_width,
                self.frame_height,
            )
            return True
        except Exception as exc:
            logger.error("Failed to open webcam %d: %s", self.camera_index, exc)
            self._cap = None
            return False

    def reconnect(self) -> bool:
        """Release and reopen the webcam device."""
        logger.warning("Attempting webcam %d reconnect...", self.camera_index)
        self.release()
        return self.start()

    def read_frame(self) -> Optional[FrameData]:
        """Capture and preprocess a single frame. Returns None on failure."""
        if not self.is_opened:
            return None
        try:
            ok, frame = self._cap.read()
        except Exception as exc:
            logger.warning("Webcam read failed: %s", exc)
            return None
        if not ok or frame is None:
            return None
        return self.preprocess_frame(frame)

    def preprocess_frame(self, frame: np.ndarray) -> FrameData:
        """Resize, optionally mirror, convert to RGB, and measure brightness."""
        resized = cv2.resize(frame, (self.frame_width, self.frame_height))
        if self.mirror:
            resized = cv2.flip(resized, 1)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        h, w = resized.shape[:2]
        return FrameData(bgr=resized, rgb=rgb, brightness=brightness, width=w, height=h)

    def release(self) -> None:
        """Release the webcam resource."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
            logger.info("Webcam %d released.", self.camera_index)

    def __enter__(self) -> "VideoCaptureModule":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
