"""M3: Adaptive Gesture Classifier Module."""

from dataclasses import dataclass
from enum import Enum
import time
from typing import Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from utils.logger import get_logger
from vision.landmarks import (
    INDEX_TIP,
    MIDDLE_TIP,
    PINKY_TIP,
    RING_TIP,
    THUMB_TIP,
    WRIST,
    HandLandmarks,
    euclidean_distance,
    get_finger_states,
)

logger = get_logger(__name__)


class GestureType(str, Enum):
    """Supported hand gesture classes for Phase 1."""

    NONE = "none"
    MOVE = "move"
    LEFT_CLICK = "left_click"
    RIGHT_CLICK = "right_click"
    DRAG = "drag"
    OPEN_PALM = "open_palm"
    FIST = "fist"
    SCROLL_UP = "scroll_up"
    SCROLL_DOWN = "scroll_down"
    VOLUME_UP = "volume_up"
    VOLUME_DOWN = "volume_down"


@dataclass
class GesturePrediction:
    """Output of the gesture classifier for a single frame."""

    gesture: GestureType
    confidence: float
    pointer_xy: Tuple[float, float]
    features: np.ndarray


def extract_features(landmarks: HandLandmarks) -> np.ndarray:
    """Extract scale-invariant geometric features normalized by palm size."""
    pts = landmarks.normalized
    palm = max(landmarks.palm_size, 1e-4)
    wrist = pts[WRIST]

    thumb_index_dist = euclidean_distance(pts[THUMB_TIP], pts[INDEX_TIP]) / palm
    index_middle_dist = euclidean_distance(pts[INDEX_TIP], pts[MIDDLE_TIP]) / palm
    thumb_middle_dist = euclidean_distance(pts[THUMB_TIP], pts[MIDDLE_TIP]) / palm

    tip_wrist_ratios = [
        euclidean_distance(pts[idx], wrist) / palm
        for idx in (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
    ]

    return np.array(
        [thumb_index_dist, index_middle_dist, thumb_middle_dist, *tip_wrist_ratios],
        dtype=np.float32,
    )


class AdaptiveGestureClassifier:
    """Classifies hand landmarks using adaptive thresholds and optional sklearn model."""

    def __init__(
        self,
        base_pinch_ratio: float = 0.35,
        base_two_finger_ratio: float = 0.38,
        drag_hold_sec: float = 0.35,
        min_confidence: float = 0.60,
        scroll_motion_thresh: float = 0.022,
        volume_motion_thresh: float = 0.020,
        sklearn_model: Optional[RandomForestClassifier] = None,
    ) -> None:
        self.base_pinch_ratio = base_pinch_ratio
        self.base_two_finger_ratio = base_two_finger_ratio
        self.drag_hold_sec = drag_hold_sec
        self.min_confidence = min_confidence
        self.scroll_motion_thresh = scroll_motion_thresh
        self.volume_motion_thresh = volume_motion_thresh
        self.sklearn_model = sklearn_model

        self._prev_pointer: Optional[Tuple[float, float]] = None
        self._prev_time: Optional[float] = None
        self._pinch_start_time: Optional[float] = None
        self._prev_scroll_y: Optional[float] = None
        self._scroll_lost_frames: int = 0
        self._prev_volume_y: Optional[float] = None

    def compute_adaptive_thresholds(
        self, palm_size: float, brightness: float, movement_speed: float
    ) -> Tuple[float, float]:
        """Dynamically adjust pinch and two-finger thresholds for user & environment."""
        # Low-light resilience: slightly relax thresholds when frame brightness is low
        light_factor = 1.12 if brightness < 75.0 else (0.97 if brightness > 190.0 else 1.0)
        # Fast-motion stability: slightly tighten pinch threshold during rapid movement
        speed_factor = 0.92 if movement_speed > 1.5 else 1.0
        # Distance/hand-size compensation for very small or very large apparent palm sizes
        scale_factor = 1.08 if palm_size < 0.08 else (0.95 if palm_size > 0.25 else 1.0)

        pinch_thresh = self.base_pinch_ratio * light_factor * speed_factor * scale_factor
        two_finger_thresh = self.base_two_finger_ratio * light_factor * scale_factor
        return pinch_thresh, two_finger_thresh

    def _estimate_speed(self, pointer_xy: Tuple[float, float], now: float) -> float:
        if self._prev_pointer is None or self._prev_time is None:
            self._prev_pointer = pointer_xy
            self._prev_time = now
            return 0.0
        dt = max(now - self._prev_time, 1e-3)
        dist = euclidean_distance(pointer_xy, self._prev_pointer)
        self._prev_pointer = pointer_xy
        self._prev_time = now
        return dist / dt

    def predict(
        self,
        landmarks: HandLandmarks,
        brightness: float = 128.0,
        now: Optional[float] = None,
    ) -> GesturePrediction:
        """Predict the current gesture from hand landmarks and frame brightness."""
        current_time = time.monotonic() if now is None else now
        pts = landmarks.normalized
        pointer_xy = (pts[INDEX_TIP][0], pts[INDEX_TIP][1])
        speed = self._estimate_speed(pointer_xy, current_time)
        features = extract_features(landmarks)

        # Optional trained scikit-learn model override when provided
        if self.sklearn_model is not None:
            probs = self.sklearn_model.predict_proba(features.reshape(1, -1))[0]
            best_idx = int(np.argmax(probs))
            label = str(self.sklearn_model.classes_[best_idx])
            conf = float(probs[best_idx])
            if conf < self.min_confidence:
                logger.debug(
                    "Low-confidence gesture '%s' (%.2f < %.2f) suppressed.",
                    label,
                    conf,
                    self.min_confidence,
                )
                return GesturePrediction(
                    gesture=GestureType.NONE,
                    confidence=conf,
                    pointer_xy=pointer_xy,
                    features=features,
                )
            try:
                gesture = GestureType(label)
            except ValueError:
                gesture = GestureType.NONE
            return GesturePrediction(
                gesture=gesture,
                confidence=conf,
                pointer_xy=pointer_xy,
                features=features,
            )

        thumb_index_ratio = float(features[0])
        index_middle_ratio = float(features[1])
        pinch_thresh, two_finger_thresh = self.compute_adaptive_thresholds(
            landmarks.palm_size, brightness, speed
        )
        fingers = get_finger_states(pts, landmarks.handedness)
        extended_count = sum(1 for v in fingers.values() if v)

        # 1. Activation / Deactivation postures
        if extended_count == 5:
            self._pinch_start_time = None
            self._prev_scroll_y = None
            self._scroll_lost_frames = 0
            self._prev_volume_y = None
            return GesturePrediction(GestureType.OPEN_PALM, 0.95, pointer_xy, features)

        if extended_count == 0:
            self._pinch_start_time = None
            self._prev_scroll_y = None
            self._scroll_lost_frames = 0
            self._prev_volume_y = None
            return GesturePrediction(GestureType.FIST, 0.95, pointer_xy, features)

        # 2. Thumb-Index Pinch -> Left Click or Drag (if held)
        if thumb_index_ratio < pinch_thresh and not fingers["ring"] and not fingers["pinky"]:
            self._prev_scroll_y = None
            self._scroll_lost_frames = 0
            self._prev_volume_y = None
            if self._pinch_start_time is None:
                self._pinch_start_time = current_time
            held_duration = current_time - self._pinch_start_time
            if held_duration >= self.drag_hold_sec:
                return GesturePrediction(GestureType.DRAG, 0.92, pointer_xy, features)
            return GesturePrediction(GestureType.LEFT_CLICK, 0.94, pointer_xy, features)

        self._pinch_start_time = None

        # 3. Three-finger (Index + Middle + Ring extended, Pinky folded) -> Scroll Up/Down
        if (
            fingers["index"]
            and fingers["middle"]
            and fingers["ring"]
            and not fingers["pinky"]
        ):
            self._prev_volume_y = None
            self._scroll_lost_frames = 0
            cur_y = pointer_xy[1]
            if self._prev_scroll_y is None:
                self._prev_scroll_y = cur_y
                return GesturePrediction(GestureType.NONE, 0.70, pointer_xy, features)
            dy = cur_y - self._prev_scroll_y
            if dy < -self.scroll_motion_thresh:
                self._prev_scroll_y = cur_y
                return GesturePrediction(GestureType.SCROLL_UP, 0.90, pointer_xy, features)
            if dy > self.scroll_motion_thresh:
                self._prev_scroll_y = cur_y
                return GesturePrediction(GestureType.SCROLL_DOWN, 0.90, pointer_xy, features)
            return GesturePrediction(GestureType.NONE, 0.70, pointer_xy, features)

        # Allow brief 2-frame landmark flicker without losing scroll anchor
        self._scroll_lost_frames += 1
        if self._scroll_lost_frames > 2:
            self._prev_scroll_y = None

        # 4. Thumb + Pinky ("Shaka") -> Volume Up / Volume Down
        if (
            fingers["thumb"]
            and fingers["pinky"]
            and not fingers["index"]
            and not fingers["middle"]
            and not fingers["ring"]
        ):
            cur_y = pts[WRIST][1]
            if self._prev_volume_y is None:
                self._prev_volume_y = cur_y
                return GesturePrediction(GestureType.NONE, 0.70, pointer_xy, features)
            dy = cur_y - self._prev_volume_y
            if dy < -self.volume_motion_thresh:
                self._prev_volume_y = cur_y
                return GesturePrediction(GestureType.VOLUME_UP, 0.90, pointer_xy, features)
            if dy > self.volume_motion_thresh:
                self._prev_volume_y = cur_y
                return GesturePrediction(GestureType.VOLUME_DOWN, 0.90, pointer_xy, features)
            return GesturePrediction(GestureType.NONE, 0.70, pointer_xy, features)

        self._prev_volume_y = None

        # 3. Two-finger (Index + Middle extended, Ring & Pinky folded) -> Right Click
        if (
            fingers["index"]
            and fingers["middle"]
            and not fingers["ring"]
            and not fingers["pinky"]
            and index_middle_ratio < two_finger_thresh
        ):
            return GesturePrediction(GestureType.RIGHT_CLICK, 0.91, pointer_xy, features)

        # 4. Index finger extended -> Cursor Move
        if fingers["index"] and not fingers["middle"] and not fingers["ring"] and not fingers["pinky"]:
            return GesturePrediction(GestureType.MOVE, 0.96, pointer_xy, features)

        return GesturePrediction(GestureType.NONE, 0.5, pointer_xy, features)
