"""M4: Activation State Control, 1-Euro Cursor Smoothing, Pinch Stabilization, and Screen Mapping."""

from dataclasses import dataclass
import math
import time
from typing import Optional, Tuple

from utils.logger import get_logger
from vision.gesture_classifier import GesturePrediction, GestureType

logger = get_logger(__name__)


@dataclass
class ControlAction:
    """Validated action output after activation gate and smoothing."""

    active: bool
    gesture: GestureType
    screen_xy: Optional[Tuple[int, int]]
    trigger_left_click: bool = False
    trigger_right_click: bool = False
    trigger_scroll_up: bool = False
    trigger_scroll_down: bool = False
    trigger_volume_up: bool = False
    trigger_volume_down: bool = False
    dragging: bool = False
    state_changed: bool = False
    hold_progress: float = 0.0


class OneEuroFilter1D:
    """Velocity-adaptive low-pass filter (Casiez et al.) for low-jitter, low-lag tracking."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.015,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = max(0.05, min_cutoff)
        self.beta = max(0.0, beta)
        self.d_cutoff = max(0.05, d_cutoff)
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, value: float, now: Optional[float] = None) -> float:
        """Filter a single scalar sample at timestamp `now`."""
        t = time.monotonic() if now is None else now
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = value
            self._dx_prev = 0.0
            self._t_prev = t
            return value

        dt = max(t - self._t_prev, 1e-3)
        dx = (value - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * value + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


class CursorSmoother:
    """Applies 1-Euro or exponential smoothing plus deadzone filtering to reduce cursor jitter."""

    def __init__(
        self,
        smoothing: float = 0.35,
        deadzone_px: int = 3,
        adaptive_1euro: bool = False,
        min_cutoff: float = 1.2,
        beta: float = 0.015,
    ) -> None:
        self.smoothing = max(0.05, min(1.0, smoothing))
        self.deadzone_px = max(0, deadzone_px)
        self.adaptive_1euro = adaptive_1euro
        self._last_xy: Optional[Tuple[float, float]] = None
        self._filter_x = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta)
        self._filter_y = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta)

    def smooth(self, target_xy: Tuple[int, int], now: Optional[float] = None) -> Tuple[int, int]:
        """Return smoothed (x, y) screen coordinates."""
        tx, ty = float(target_xy[0]), float(target_xy[1])
        if self._last_xy is None:
            self._last_xy = (tx, ty)
            if self.adaptive_1euro:
                self._filter_x.filter(tx, now=now)
                self._filter_y.filter(ty, now=now)
            return int(tx), int(ty)

        lx, ly = self._last_xy
        if abs(tx - lx) < self.deadzone_px and abs(ty - ly) < self.deadzone_px:
            return int(lx), int(ly)

        if self.adaptive_1euro:
            nx = self._filter_x.filter(tx, now=now)
            ny = self._filter_y.filter(ty, now=now)
        else:
            nx = lx + self.smoothing * (tx - lx)
            ny = ly + self.smoothing * (ty - ly)

        self._last_xy = (nx, ny)
        return int(nx), int(ny)

    def reset(self) -> None:
        """Reset smoother state."""
        self._last_xy = None
        self._filter_x.reset()
        self._filter_y.reset()


class ActivationController:
    """Gates gesture commands behind an explicit active state to prevent accidental actions."""

    def __init__(
        self,
        screen_width: int = 1920,
        screen_height: int = 1080,
        frame_margin: float = 0.15,
        activate_hold_sec: float = 0.5,
        deactivate_hold_sec: float = 0.5,
        click_cooldown_sec: float = 0.35,
        scroll_cooldown_sec: float = 0.12,
        volume_cooldown_sec: float = 0.18,
        smoothing: float = 0.35,
        deadzone_px: int = 3,
        adaptive_1euro: bool = True,
        min_cutoff: float = 1.2,
        beta: float = 0.015,
        pinch_stabilize: bool = True,
    ) -> None:
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.frame_margin = frame_margin
        self.activate_hold_sec = activate_hold_sec
        self.deactivate_hold_sec = deactivate_hold_sec
        self.click_cooldown_sec = click_cooldown_sec
        self.scroll_cooldown_sec = scroll_cooldown_sec
        self.volume_cooldown_sec = volume_cooldown_sec
        self.pinch_stabilize = pinch_stabilize

        self.is_active: bool = False
        self.smoother = CursorSmoother(
            smoothing=smoothing,
            deadzone_px=deadzone_px,
            adaptive_1euro=adaptive_1euro,
            min_cutoff=min_cutoff,
            beta=beta,
        )

        self._palm_start: Optional[float] = None
        self._fist_start: Optional[float] = None
        self._last_left_click: float = 0.0
        self._last_right_click: float = 0.0
        self._last_scroll: float = 0.0
        self._last_volume: float = 0.0
        self._is_dragging: bool = False
        self._last_stable_xy: Optional[Tuple[int, int]] = None

    def map_to_screen(
        self, norm_xy: Tuple[float, float], now: Optional[float] = None
    ) -> Tuple[int, int]:
        """Map normalized [0, 1] camera coordinates to screen pixels safely away from corners."""
        m = self.frame_margin
        span = max(1.0 - 2.0 * m, 1e-3)
        nx = max(0.0, min(1.0, (norm_xy[0] - m) / span))
        ny = max(0.0, min(1.0, (norm_xy[1] - m) / span))
        margin_px = 5
        sx = max(margin_px, min(self.screen_width - 1 - margin_px, int(nx * (self.screen_width - 1))))
        sy = max(margin_px, min(self.screen_height - 1 - margin_px, int(ny * (self.screen_height - 1))))
        return self.smoother.smooth((sx, sy), now=now)

    def process(
        self, prediction: GesturePrediction, now: Optional[float] = None
    ) -> ControlAction:
        """Update activation state and return validated OS control action."""
        t = time.monotonic() if now is None else now
        gesture = prediction.gesture
        state_changed = False

        # Handle activation (OPEN_PALM hold) when inactive
        if not self.is_active:
            self._fist_start = None
            self._last_stable_xy = None
            hold_progress = 0.0
            if gesture == GestureType.OPEN_PALM:
                if self._palm_start is None:
                    self._palm_start = t
                elapsed = max(0.0, t - self._palm_start)
                hold_progress = min(1.0, elapsed / max(self.activate_hold_sec, 1e-3))
                if elapsed >= self.activate_hold_sec:
                    self.is_active = True
                    self._palm_start = None
                    self.smoother.reset()
                    state_changed = True
                    hold_progress = 1.0
                    logger.info("Vision activation state -> ACTIVE")
            else:
                self._palm_start = None
            return ControlAction(
                active=self.is_active,
                gesture=gesture,
                screen_xy=None,
                state_changed=state_changed,
                hold_progress=hold_progress,
            )

        # Handle deactivation (FIST hold) when active
        fist_progress = 0.0
        if gesture == GestureType.FIST:
            if self._fist_start is None:
                self._fist_start = t
            elapsed = max(0.0, t - self._fist_start)
            fist_progress = min(1.0, elapsed / max(self.deactivate_hold_sec, 1e-3))
            if elapsed >= self.deactivate_hold_sec:
                self.is_active = False
                self._fist_start = None
                self._is_dragging = False
                self._last_stable_xy = None
                self.smoother.reset()
                logger.info("Vision activation state -> INACTIVE")
                return ControlAction(
                    active=False,
                    gesture=gesture,
                    screen_xy=None,
                    state_changed=True,
                    hold_progress=1.0,
                )
        else:
            self._fist_start = None

        # Pinch stabilization: freeze pointer coordinates during click gestures
        if self.pinch_stabilize and gesture in (GestureType.LEFT_CLICK, GestureType.RIGHT_CLICK):
            if self._last_stable_xy is None:
                self._last_stable_xy = self.map_to_screen(prediction.pointer_xy, now=t)
            click_xy = self._last_stable_xy
        else:
            click_xy = None

        trigger_left = False
        trigger_right = False
        trigger_scroll_up = False
        trigger_scroll_down = False
        trigger_volume_up = False
        trigger_volume_down = False

        if gesture == GestureType.LEFT_CLICK:
            if t - self._last_left_click >= self.click_cooldown_sec:
                trigger_left = True
                self._last_left_click = t
        elif gesture == GestureType.RIGHT_CLICK:
            if t - self._last_right_click >= self.click_cooldown_sec:
                trigger_right = True
                self._last_right_click = t
        elif gesture in (GestureType.SCROLL_UP, GestureType.SCROLL_DOWN):
            if t - self._last_scroll >= self.scroll_cooldown_sec:
                trigger_scroll_up = gesture == GestureType.SCROLL_UP
                trigger_scroll_down = gesture == GestureType.SCROLL_DOWN
                self._last_scroll = t
        elif gesture in (GestureType.VOLUME_UP, GestureType.VOLUME_DOWN):
            if t - self._last_volume >= self.volume_cooldown_sec:
                trigger_volume_up = gesture == GestureType.VOLUME_UP
                trigger_volume_down = gesture == GestureType.VOLUME_DOWN
                self._last_volume = t

        self._is_dragging = gesture == GestureType.DRAG

        move_xy: Optional[Tuple[int, int]] = None
        if gesture in (GestureType.MOVE, GestureType.DRAG):
            move_xy = self.map_to_screen(prediction.pointer_xy, now=t)
            self._last_stable_xy = move_xy

        return ControlAction(
            active=True,
            gesture=gesture,
            screen_xy=move_xy if move_xy is not None else click_xy,
            trigger_left_click=trigger_left,
            trigger_right_click=trigger_right,
            trigger_scroll_up=trigger_scroll_up,
            trigger_scroll_down=trigger_scroll_down,
            trigger_volume_up=trigger_volume_up,
            trigger_volume_down=trigger_volume_down,
            dragging=self._is_dragging,
            state_changed=state_changed,
            hold_progress=fist_progress,
        )
