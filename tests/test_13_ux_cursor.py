"""Unit tests for UX Step 2: 1-Euro Filter, Pinch Stabilization, and Hold Progress."""

from __future__ import annotations

import numpy as np

from app_ui.hud import FloatingHUD
from utils.config import load_config
from vision.activation_control import ActivationController, CursorSmoother, OneEuroFilter1D
from vision.gesture_classifier import GesturePrediction, GestureType


def test_1euro_filter_smooths_slow_jitter_and_tracks_fast_sweep():
    flt = OneEuroFilter1D(min_cutoff=1.0, beta=0.05)
    # Slow jitter around 500
    t = 0.0
    outputs = []
    for i, val in enumerate([500.0, 505.0, 495.0, 504.0, 496.0]):
        outputs.append(flt.filter(val, now=t + i * 0.033))
    # Should dampen oscillation significantly (< 5 px amplitude)
    assert max(outputs[1:]) - min(outputs[1:]) < 6.0

    # Fast jump to 1200 -> adapts quickly with low lag
    fast_out = flt.filter(1200.0, now=t + 6 * 0.033)
    assert fast_out > 900.0


def test_cursor_smoother_1euro_mode():
    smoother = CursorSmoother(deadzone_px=2, adaptive_1euro=True, min_cutoff=1.2, beta=0.02)
    assert smoother.smooth((100, 100), now=0.0) == (100, 100)
    # Within deadzone -> stays locked
    assert smoother.smooth((101, 101), now=0.033) == (100, 100)
    x, y = smoother.smooth((600, 400), now=0.066)
    assert 100 < x <= 600 and 100 < y <= 400


def test_pinch_click_stabilization_preserves_pre_pinch_position():
    ctrl = ActivationController(
        screen_width=1920,
        screen_height=1080,
        adaptive_1euro=True,
        pinch_stabilize=True,
        click_cooldown_sec=0.0,
    )
    ctrl.is_active = True
    feats = np.zeros(8, dtype=np.float32)

    move_action = ctrl.process(
        GesturePrediction(GestureType.MOVE, 0.95, (0.5, 0.5), feats), now=1.0
    )
    stable_xy = move_action.screen_xy
    assert stable_xy is not None

    # Pointer drifts during pinch -> stabilized click stays at pre-pinch position
    click_action = ctrl.process(
        GesturePrediction(GestureType.LEFT_CLICK, 0.95, (0.55, 0.60), feats), now=1.033
    )
    assert click_action.trigger_left_click is True
    assert click_action.screen_xy == stable_xy


def test_hold_progress_ramps_0_to_1_for_activation_and_deactivation():
    ctrl = ActivationController(activate_hold_sec=0.5, deactivate_hold_sec=0.5)
    feats = np.zeros(8, dtype=np.float32)
    palm = GesturePrediction(GestureType.OPEN_PALM, 0.95, (0.5, 0.5), feats)
    fist = GesturePrediction(GestureType.FIST, 0.95, (0.5, 0.5), feats)

    a0 = ctrl.process(palm, now=10.0)
    assert a0.active is False and a0.hold_progress == 0.0

    a_mid = ctrl.process(palm, now=10.25)
    assert a_mid.active is False and 0.45 <= a_mid.hold_progress <= 0.55

    a_done = ctrl.process(palm, now=10.55)
    assert a_done.active is True and a_done.hold_progress == 1.0

    f_mid = ctrl.process(fist, now=11.25)
    assert f_mid.active is True and f_mid.hold_progress == 0.0
    f_mid2 = ctrl.process(fist, now=11.50)
    assert f_mid2.active is True and 0.45 <= f_mid2.hold_progress <= 0.55

    f_done = ctrl.process(fist, now=11.80)
    assert f_done.active is False and f_done.hold_progress == 1.0


def test_hud_shows_hold_progress_percentage():
    hud = FloatingHUD()
    hud.set_vision_state(False, "open_palm", hold_progress=0.6)
    lines = hud.format_status_lines(hud.get_snapshot())
    assert "[60%]" in lines["pill"]


def test_config_contains_1euro_and_pinch_stabilize_settings():
    cfg = load_config()
    assert cfg["vision"]["adaptive_1euro"] is True
    assert cfg["vision"]["pinch_stabilize"] is True
    assert cfg["vision"]["one_euro_min_cutoff"] == 1.2


def test_map_to_screen_clamps_away_from_failsafe_corners():
    ctrl = ActivationController(screen_width=1920, screen_height=1080, adaptive_1euro=False)
    x0, y0 = ctrl.map_to_screen((0.0, 0.0))
    ctrl.smoother.reset()
    x1, y1 = ctrl.map_to_screen((1.0, 1.0))
    assert x0 >= 5 and y0 >= 5
    assert x1 <= 1914 and y1 <= 1074
