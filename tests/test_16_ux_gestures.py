"""Unit tests for UX Step 5: Extra One-Handed Gestures (Scroll & Volume)."""

from __future__ import annotations

import numpy as np

from audio.intent_parser import CommandAction, CommandIntent
from fusion.engine import FusionEngine, IntentType
from vision.activation_control import ActivationController, ControlAction
from vision.gesture_classifier import AdaptiveGestureClassifier, GesturePrediction, GestureType
from vision.landmarks import (
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_PIP,
    RING_TIP,
    THUMB_IP,
    THUMB_TIP,
    WRIST,
    HandLandmarks,
    compute_palm_size,
)


def _base_pts(dy: float = 0.0) -> list[tuple[float, float, float]]:
    pts = [(0.5, 0.7 + dy, 0.0) for _ in range(21)]
    pts[WRIST] = (0.5, 0.8 + dy, 0.0)
    pts[MIDDLE_MCP] = (0.5, 0.6 + dy, 0.0)
    pts[PINKY_MCP] = (0.6, 0.65 + dy, 0.0)
    for pip in (INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP):
        pts[pip] = (0.5, 0.62 + dy, 0.0)
    pts[THUMB_IP] = (0.55, 0.66 + dy, 0.0)
    pts[THUMB_TIP] = (0.57, 0.65 + dy, 0.0)
    pts[INDEX_TIP] = (0.48, 0.68 + dy, 0.0)
    pts[MIDDLE_TIP] = (0.50, 0.68 + dy, 0.0)
    pts[RING_TIP] = (0.53, 0.68 + dy, 0.0)
    pts[PINKY_TIP] = (0.56, 0.68 + dy, 0.0)
    return pts


def _make_hand(pts: list[tuple[float, float, float]]) -> HandLandmarks:
    return HandLandmarks(
        normalized=pts,
        pixels=[(int(x * 640), int(y * 480)) for x, y, _ in pts],
        palm_size=compute_palm_size(pts),
    )


def _three_finger_hand(dy: float = 0.0) -> HandLandmarks:
    pts = _base_pts(dy=dy)
    pts[INDEX_TIP] = (0.45, 0.35 + dy, 0.0)
    pts[MIDDLE_TIP] = (0.50, 0.32 + dy, 0.0)
    pts[RING_TIP] = (0.55, 0.35 + dy, 0.0)
    return _make_hand(pts)


def _shaka_hand(dy: float = 0.0) -> HandLandmarks:
    pts = _base_pts(dy=dy)
    pts[THUMB_TIP] = (0.35, 0.60 + dy, 0.0)
    pts[PINKY_TIP] = (0.65, 0.38 + dy, 0.0)
    return _make_hand(pts)


def test_three_finger_scroll_up_and_down():
    clf = AdaptiveGestureClassifier(scroll_motion_thresh=0.015)

    # First frame initializes baseline
    p0 = clf.predict(_three_finger_hand(dy=0.0), now=1.0)
    assert p0.gesture == GestureType.NONE

    # Move hand upward -> SCROLL_UP
    p_up = clf.predict(_three_finger_hand(dy=-0.05), now=1.1)
    assert p_up.gesture == GestureType.SCROLL_UP

    # Move hand downward -> SCROLL_DOWN
    p_down = clf.predict(_three_finger_hand(dy=0.05), now=1.2)
    assert p_down.gesture == GestureType.SCROLL_DOWN


def test_shaka_volume_up_and_down():
    clf = AdaptiveGestureClassifier(volume_motion_thresh=0.015)

    p0 = clf.predict(_shaka_hand(dy=0.0), now=1.0)
    assert p0.gesture == GestureType.NONE

    p_up = clf.predict(_shaka_hand(dy=-0.05), now=1.1)
    assert p_up.gesture == GestureType.VOLUME_UP

    p_down = clf.predict(_shaka_hand(dy=0.05), now=1.2)
    assert p_down.gesture == GestureType.VOLUME_DOWN


def test_activation_controller_and_fusion_for_scroll_and_volume():
    ctrl = ActivationController(scroll_cooldown_sec=0.1, volume_cooldown_sec=0.1)
    ctrl.is_active = True
    fusion = FusionEngine()
    feats = np.zeros(8, dtype=np.float32)

    a_su = ctrl.process(GesturePrediction(GestureType.SCROLL_UP, 0.9, (0.5, 0.5), feats), now=1.0)
    assert a_su.trigger_scroll_up is True
    assert fusion.process_vision(a_su, now=1.0).intent_type == IntentType.SCROLL_UP

    # Cooldown suppresses immediate repeat
    a_su2 = ctrl.process(GesturePrediction(GestureType.SCROLL_UP, 0.9, (0.5, 0.5), feats), now=1.02)
    assert a_su2.trigger_scroll_up is False

    a_vu = ctrl.process(GesturePrediction(GestureType.VOLUME_UP, 0.9, (0.5, 0.5), feats), now=1.5)
    assert a_vu.trigger_volume_up is True
    assert fusion.process_vision(a_vu, now=1.5).intent_type == IntentType.VOLUME_UP

    # Audio suppression blocks gesture volume right after voice command
    fusion.process_audio_command(CommandIntent(CommandAction.COPY, "copy", 0.9), now=2.0)
    a_vd = ctrl.process(GesturePrediction(GestureType.VOLUME_DOWN, 0.9, (0.5, 0.5), feats), now=2.05)
    assert fusion.process_vision(a_vd, now=2.05).intent_type == IntentType.NONE
