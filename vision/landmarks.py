"""M2: Hand Landmark Extraction Module using MediaPipe Hands / HandLandmarker."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)

# MediaPipe 21-landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

DEFAULT_TASK_MODEL = Path(__file__).parent.parent / "models" / "hand_landmarker.task"


@dataclass
class HandLandmarks:
    """Extracted 21 hand landmarks in normalized and pixel coordinates."""

    normalized: List[Tuple[float, float, float]]
    pixels: List[Tuple[int, int]]
    palm_size: float
    handedness: str = "Right"


def euclidean_distance(p1: Tuple[float, ...], p2: Tuple[float, ...]) -> float:
    """Compute 2D Euclidean distance between two points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def compute_palm_size(normalized: List[Tuple[float, float, float]]) -> float:
    """Estimate hand scale as distance from wrist (0) to middle finger MCP (9)."""
    if len(normalized) < 10:
        return 0.0
    return max(euclidean_distance(normalized[WRIST], normalized[MIDDLE_MCP]), 1e-4)


def get_finger_states(
    normalized: List[Tuple[float, float, float]], handedness: str = "Right"
) -> Dict[str, bool]:
    """Determine whether each of the 5 fingers is extended (True) or folded (False)."""
    if len(normalized) < 21:
        return {f: False for f in ("thumb", "index", "middle", "ring", "pinky")}

    thumb_extended = euclidean_distance(
        normalized[THUMB_TIP], normalized[PINKY_MCP]
    ) > euclidean_distance(normalized[THUMB_IP], normalized[PINKY_MCP]) * 1.15

    wrist = normalized[WRIST]
    return {
        "thumb": thumb_extended,
        "index": euclidean_distance(normalized[INDEX_TIP], wrist)
        > euclidean_distance(normalized[INDEX_PIP], wrist) * 1.05,
        "middle": euclidean_distance(normalized[MIDDLE_TIP], wrist)
        > euclidean_distance(normalized[MIDDLE_PIP], wrist) * 1.05,
        "ring": euclidean_distance(normalized[RING_TIP], wrist)
        > euclidean_distance(normalized[RING_PIP], wrist) * 1.05,
        "pinky": euclidean_distance(normalized[PINKY_TIP], wrist)
        > euclidean_distance(normalized[PINKY_PIP], wrist) * 1.05,
    }


def _resolve_task_model_path(model_path: Optional[Path | str]) -> Optional[Path]:
    """Find an existing hand_landmarker.task file in local models/ or APPDATA."""
    appdata = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    candidates = []
    if model_path is not None:
        candidates.append(Path(model_path))
    candidates.extend([
        DEFAULT_TASK_MODEL,
        appdata / "VirtualMouse" / "models" / "hand_landmarker.task",
    ])
    for candidate in candidates:
        try:
            if candidate.exists() and candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


class HandLandmarkExtractor:
    """Detects and extracts 21 hand landmarks from RGB frames using MediaPipe.

    Supports both legacy ``mp.solutions.hands`` and MediaPipe Tasks ``HandLandmarker``.
    Degrades gracefully (``is_ready = False``) if the task model file is missing.
    """

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.7,
        model_path: Optional[Path | str] = None,
    ) -> None:
        self._max_num_hands = max_num_hands
        self._min_detection_confidence = min_detection_confidence
        self._min_tracking_confidence = min_tracking_confidence
        self._model_path = model_path
        self._backend: str = "none"
        self._hands = None
        self._landmarker = None
        self.is_ready: bool = False
        self._initialize()

    def _initialize(self) -> None:
        """Initialize or re-initialize the underlying MediaPipe backend."""
        if self.is_ready:
            return

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=self._max_num_hands,
                min_detection_confidence=self._min_detection_confidence,
                min_tracking_confidence=self._min_tracking_confidence,
            )
            self._backend = "solutions"
            self.is_ready = True
            logger.info("Initialized MediaPipe legacy mp.solutions.hands backend.")
            return

        resolved = _resolve_task_model_path(self._model_path)
        if resolved is None:
            logger.warning(
                "MediaPipe hand_landmarker.task not found; hand tracking degraded until downloaded."
            )
            return

        try:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision as mp_vision

            options = mp_vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(resolved)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=self._max_num_hands,
                min_hand_detection_confidence=self._min_detection_confidence,
                min_tracking_confidence=self._min_tracking_confidence,
            )
            self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
            self._backend = "tasks"
            self.is_ready = True
            logger.info("Initialized MediaPipe HandLandmarker (%s).", resolved)
        except Exception as exc:
            logger.error("Failed to initialize MediaPipe HandLandmarker: %s", exc)
            self.is_ready = False

    def reopen(self) -> bool:
        """Re-initialize MediaPipe backend after a previous close()."""
        self._initialize()
        return self.is_ready

    def extract(self, rgb_frame: np.ndarray) -> Optional[HandLandmarks]:
        """Extract landmarks for the primary detected hand, or None if no hand found."""
        if not self.is_ready:
            return None

        h, w = rgb_frame.shape[:2]

        try:
            if self._backend == "solutions" and self._hands is not None:
                results = self._hands.process(rgb_frame)
                if not results.multi_hand_landmarks:
                    return None
                hand_lms = results.multi_hand_landmarks[0]
                normalized = [(lm.x, lm.y, lm.z) for lm in hand_lms.landmark]
                handedness = "Right"
                if results.multi_handedness:
                    handedness = results.multi_handedness[0].classification[0].label
            elif self._backend == "tasks" and self._landmarker is not None:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                results = self._landmarker.detect(mp_image)
                if not results.hand_landmarks:
                    return None
                hand_lms = results.hand_landmarks[0]
                normalized = [(lm.x, lm.y, lm.z) for lm in hand_lms]
                handedness = "Right"
                if results.handedness and results.handedness[0]:
                    handedness = results.handedness[0][0].category_name
            else:
                return None
        except Exception as exc:
            logger.warning("Hand landmark extraction error: %s", exc)
            return None

        pixels = [(int(x * w), int(y * h)) for x, y, _ in normalized]
        palm_size = compute_palm_size(normalized)
        return HandLandmarks(
            normalized=normalized,
            pixels=pixels,
            palm_size=palm_size,
            handedness=handedness,
        )

    def draw_landmarks(self, bgr_frame: np.ndarray, landmarks: HandLandmarks) -> np.ndarray:
        """Draw 21 hand landmarks and connections onto a BGR frame."""
        pts = landmarks.pixels
        for start, end in HAND_CONNECTIONS:
            if start < len(pts) and end < len(pts):
                cv2.line(bgr_frame, pts[start], pts[end], (0, 180, 0), 2)
        for x, y in pts:
            cv2.circle(bgr_frame, (x, y), 4, (0, 255, 0), -1)
        return bgr_frame

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._hands is not None:
            try:
                self._hands.close()
            except Exception:
                pass
            self._hands = None
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        self.is_ready = False
