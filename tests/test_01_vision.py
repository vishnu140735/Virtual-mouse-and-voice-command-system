"""Unit tests for Phase 1 Vision Modules (M1-M4)."""

import numpy as np

from vision.activation_control import ActivationController, CursorSmoother
from vision.capture import VideoCaptureModule
from vision.gesture_classifier import (
    AdaptiveGestureClassifier,
    GestureType,
    extract_features,
)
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
    get_finger_states,
)


def _make_blank_landmarks() -> list[tuple[float, float, float]]:
    pts = [(0.5, 0.7, 0.0) for _ in range(21)]
    pts[WRIST] = (0.5, 0.8, 0.0)
    pts[MIDDLE_MCP] = (0.5, 0.6, 0.0)
    pts[PINKY_MCP] = (0.6, 0.65, 0.0)
    # Default all fingers folded near palm
    for pip in (THUMB_IP, INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP):
        pts[pip] = (0.5, 0.62, 0.0)
    pts[THUMB_IP] = (0.55, 0.66, 0.0)
    pts[THUMB_TIP] = (0.57, 0.65, 0.0)
    pts[INDEX_TIP] = (0.48, 0.68, 0.0)
    pts[MIDDLE_TIP] = (0.50, 0.68, 0.0)
    pts[RING_TIP] = (0.53, 0.68, 0.0)
    pts[PINKY_TIP] = (0.56, 0.68, 0.0)
    return pts


def _make_hand(pts: list[tuple[float, float, float]]) -> HandLandmarks:
    palm = compute_palm_size(pts)
    pixels = [(int(x * 640), int(y * 480)) for x, y, _ in pts]
    return HandLandmarks(normalized=pts, pixels=pixels, palm_size=palm)


def test_preprocess_frame_dimensions_and_brightness():
    cap = VideoCaptureModule(frame_width=320, frame_height=240, mirror=False)
    raw = np.full((480, 640, 3), 100, dtype=np.uint8)
    frame = cap.preprocess_frame(raw)
    assert frame.width == 320
    assert frame.height == 240
    assert frame.bgr.shape == (240, 320, 3)
    assert frame.rgb.shape == (240, 320, 3)
    assert 99.0 <= frame.brightness <= 101.0


def test_finger_states_and_open_palm():
    pts = _make_blank_landmarks()
    pts[THUMB_TIP] = (0.35, 0.60, 0.0)
    pts[INDEX_TIP] = (0.44, 0.35, 0.0)
    pts[MIDDLE_TIP] = (0.50, 0.32, 0.0)
    pts[RING_TIP] = (0.56, 0.35, 0.0)
    pts[PINKY_TIP] = (0.62, 0.40, 0.0)

    hand = _make_hand(pts)
    states = get_finger_states(hand.normalized)
    assert all(states.values())

    classifier = AdaptiveGestureClassifier()
    pred = classifier.predict(hand, brightness=128.0, now=1.0)
    assert pred.gesture == GestureType.OPEN_PALM


def test_move_gesture():
    pts = _make_blank_landmarks()
    pts[INDEX_TIP] = (0.45, 0.35, 0.0)  # Only index extended
    hand = _make_hand(pts)

    classifier = AdaptiveGestureClassifier()
    pred = classifier.predict(hand, brightness=128.0, now=1.0)
    assert pred.gesture == GestureType.MOVE
    assert extract_features(hand).shape == (8,)


def test_left_click_and_drag_progression():
    pts = _make_blank_landmarks()
    pts[INDEX_TIP] = (0.45, 0.45, 0.0)
    pts[THUMB_TIP] = (0.46, 0.46, 0.0)  # Close pinch
    hand = _make_hand(pts)

    classifier = AdaptiveGestureClassifier(drag_hold_sec=0.35)
    p1 = classifier.predict(hand, brightness=128.0, now=1.0)
    assert p1.gesture == GestureType.LEFT_CLICK

    p2 = classifier.predict(hand, brightness=128.0, now=1.5)
    assert p2.gesture == GestureType.DRAG


def test_right_click_two_finger_gesture():
    pts = _make_blank_landmarks()
    pts[INDEX_TIP] = (0.48, 0.35, 0.0)
    pts[MIDDLE_TIP] = (0.51, 0.36, 0.0)  # Index + middle extended and close
    hand = _make_hand(pts)

    classifier = AdaptiveGestureClassifier()
    pred = classifier.predict(hand, brightness=128.0, now=1.0)
    assert pred.gesture == GestureType.RIGHT_CLICK


def test_activation_controller_gating_and_smoothing():
    controller = ActivationController(
        screen_width=1920,
        screen_height=1080,
        activate_hold_sec=0.5,
        deactivate_hold_sec=0.5,
    )
    feats = np.zeros(8, dtype=np.float32)

    # Inactive by default: MOVE should be ignored
    from vision.gesture_classifier import GesturePrediction

    move_pred = GesturePrediction(GestureType.MOVE, 0.95, (0.5, 0.5), feats)
    action = controller.process(move_pred, now=1.0)
    assert not action.active
    assert action.screen_xy is None

    # Hold OPEN_PALM to activate
    palm_pred = GesturePrediction(GestureType.OPEN_PALM, 0.95, (0.5, 0.5), feats)
    assert not controller.process(palm_pred, now=2.0).active
    act_on = controller.process(palm_pred, now=2.6)
    assert act_on.active
    assert act_on.state_changed

    # Now MOVE produces screen coordinates
    move_action = controller.process(move_pred, now=3.0)
    assert move_action.active
    assert move_action.screen_xy is not None

    # Hold FIST to deactivate
    fist_pred = GesturePrediction(GestureType.FIST, 0.95, (0.5, 0.5), feats)
    assert controller.process(fist_pred, now=4.0).active
    act_off = controller.process(fist_pred, now=4.6)
    assert not act_off.active
    assert act_off.state_changed


def test_cursor_smoother_deadzone():
    smoother = CursorSmoother(smoothing=0.5, deadzone_px=5)
    assert smoother.smooth((100, 100)) == (100, 100)
    # Within deadzone -> stays at (100, 100)
    assert smoother.smooth((102, 103)) == (100, 100)
    # Outside deadzone -> moves smoothly
    x, y = smoother.smooth((200, 200))
    assert 100 < x < 200 and 100 < y < 200
