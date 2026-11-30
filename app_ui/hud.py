"""Always-on-top click-through Floating Status Pill & Confirmation Banner."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Dict, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class HudState:
    """Thread-safe snapshot of what the floating HUD displays."""

    vision_active: bool = False
    gesture_label: str = "none"
    hold_progress: float = 0.0
    audio_mode: str = "idle"
    confirm_action: Optional[str] = None
    confirm_deadline: Optional[float] = None
    toast_message: Optional[str] = None
    toast_deadline: Optional[float] = None


def _make_click_through_windows(hwnd: int) -> None:
    """Enable WS_EX_LAYERED | WS_EX_TRANSPARENT on Windows so HUD never steals clicks."""
    try:
        import ctypes

        gwl_exstyle = -20
        ws_ex_layered = 0x00080000
        ws_ex_transparent = 0x00000020
        ws_ex_noactivate = 0x08000000
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, gwl_exstyle)
        user32.SetWindowLongW(
            hwnd,
            gwl_exstyle,
            style | ws_ex_layered | ws_ex_transparent | ws_ex_noactivate,
        )
    except Exception:
        pass


class FloatingHUD:
    """Translucent, always-on-top status pill and confirmation countdown banner."""

    def __init__(
        self,
        opacity: float = 0.88,
        position: str = "top-right",
        refresh_ms: int = 100,
    ) -> None:
        self.opacity = max(0.3, min(1.0, opacity))
        self.position = position
        self.refresh_ms = refresh_ms

        self._lock = threading.Lock()
        self._state = HudState()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False

    # ------------------------------------------------------------------
    # Thread-safe state mutators
    # ------------------------------------------------------------------

    def set_vision_state(
        self, active: bool, gesture: str = "none", hold_progress: float = 0.0
    ) -> None:
        with self._lock:
            self._state.vision_active = active
            self._state.gesture_label = gesture
            self._state.hold_progress = max(0.0, min(1.0, float(hold_progress)))

    def set_audio_mode(self, mode: str) -> None:
        with self._lock:
            self._state.audio_mode = mode

    def set_confirm_pending(
        self, action_name: Optional[str], timeout_sec: float = 4.0, now: Optional[float] = None
    ) -> None:
        t = time.monotonic() if now is None else now
        with self._lock:
            if action_name:
                self._state.confirm_action = action_name
                self._state.confirm_deadline = t + max(0.1, timeout_sec)
            else:
                self._state.confirm_action = None
                self._state.confirm_deadline = None

    def set_toast(
        self, message: str, duration_sec: float = 2.0, now: Optional[float] = None
    ) -> None:
        t = time.monotonic() if now is None else now
        with self._lock:
            self._state.toast_message = message
            self._state.toast_deadline = t + max(0.2, duration_sec)

    def get_snapshot(self, now: Optional[float] = None) -> Dict[str, Any]:
        """Return the current display snapshot, expiring stale toast/confirm timers."""
        t = time.monotonic() if now is None else now
        with self._lock:
            confirm_remaining: Optional[float] = None
            confirm_action = self._state.confirm_action
            if confirm_action and self._state.confirm_deadline is not None:
                rem = self._state.confirm_deadline - t
                if rem > 0:
                    confirm_remaining = round(rem, 1)
                else:
                    confirm_action = None
                    self._state.confirm_action = None
                    self._state.confirm_deadline = None

            toast = self._state.toast_message
            if toast and self._state.toast_deadline is not None and t >= self._state.toast_deadline:
                toast = None
                self._state.toast_message = None
                self._state.toast_deadline = None

            return {
                "vision_active": self._state.vision_active,
                "gesture_label": self._state.gesture_label,
                "hold_progress": self._state.hold_progress,
                "audio_mode": self._state.audio_mode,
                "confirm_action": confirm_action,
                "confirm_remaining_sec": confirm_remaining,
                "toast_message": toast,
            }

    @staticmethod
    def format_status_lines(snapshot: Dict[str, Any]) -> Dict[str, str]:
        """Format snapshot fields into human-readable pill & banner strings."""
        vision_txt = "ACTIVE" if snapshot["vision_active"] else "PAUSED"
        gesture = snapshot.get("gesture_label", "none")
        hold = float(snapshot.get("hold_progress", 0.0))
        hold_txt = f" [{int(hold * 100)}%]" if 0.0 < hold < 1.0 else ""
        audio = str(snapshot.get("audio_mode", "idle")).upper()
        pill = f"Gesture: {vision_txt} ({gesture}){hold_txt}  |  Voice: {audio}"

        banner = ""
        if snapshot.get("confirm_action"):
            act = str(snapshot["confirm_action"]).replace("_", " ").upper()
            rem = snapshot.get("confirm_remaining_sec")
            timer = f" ({rem:.1f}s)" if rem is not None else ""
            banner = f"CONFIRM {act}{timer}: Say YES / Left-Click  |  NO to cancel"
        elif snapshot.get("toast_message"):
            banner = str(snapshot["toast_message"])

        return {"pill": pill, "banner": banner}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> bool:
        """Start the floating HUD window in a background thread."""
        if self._running:
            return True
        try:
            import tkinter  # noqa: F401
        except Exception as exc:
            logger.warning("Floating HUD unavailable (tkinter missing: %s).", exc)
            return False

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_tk, daemon=True, name="floating-hud")
        self._thread.start()
        self._running = True
        return True

    def stop(self) -> None:
        """Close the floating HUD window cleanly."""
        self._stop_event.set()
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def _compute_geometry(self, root, width: int, height: int) -> str:
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        margin = 16
        if self.position == "top-left":
            x, y = margin, margin
        elif self.position == "bottom-right":
            x, y = max(0, sw - width - margin), max(0, sh - height - margin - 48)
        elif self.position == "bottom-left":
            x, y = margin, max(0, sh - height - margin - 48)
        else:  # top-right default
            x, y = max(0, sw - width - margin), margin
        return f"{width}x{height}+{x}+{y}"

    def _run_tk(self) -> None:
        try:
            import tkinter as tk

            root = tk.Tk()
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.attributes("-alpha", self.opacity)
            root.configure(bg="#111827")

            container = tk.Frame(root, bg="#111827", padx=12, pady=7, bd=1, relief="solid")
            container.pack(fill="both", expand=True)

            pill_label = tk.Label(
                container,
                text="",
                fg="#E5E7EB",
                bg="#111827",
                font=("Segoe UI", 9, "bold"),
            )
            pill_label.pack(anchor="w")

            banner_label = tk.Label(
                container,
                text="",
                fg="#FDE68A",
                bg="#7C2D12",
                font=("Segoe UI", 9, "bold"),
                padx=8,
                pady=3,
            )

            root.update_idletasks()
            _make_click_through_windows(root.winfo_id())

            def _tick() -> None:
                if self._stop_event.is_set():
                    root.destroy()
                    return

                snap = self.get_snapshot()
                lines = self.format_status_lines(snap)
                pill_color = "#4ADE80" if snap["vision_active"] else "#FBBF24"
                pill_label.configure(text=lines["pill"], fg=pill_color)

                if lines["banner"]:
                    bg = "#991B1B" if snap.get("confirm_action") else "#1E3A8A"
                    fg = "#FEF2F2" if snap.get("confirm_action") else "#DBEAFE"
                    banner_label.configure(text=lines["banner"], bg=bg, fg=fg)
                    if not banner_label.winfo_ismapped():
                        banner_label.pack(fill="x", pady=(5, 0))
                elif banner_label.winfo_ismapped():
                    banner_label.pack_forget()

                root.update_idletasks()
                w = max(320, root.winfo_reqwidth())
                h = max(36, root.winfo_reqheight())
                root.geometry(self._compute_geometry(root, w, h))
                root.after(self.refresh_ms, _tick)

            root.after(50, _tick)
            root.mainloop()
        except Exception as exc:
            logger.debug("Floating HUD loop stopped (%s).", exc)
        finally:
            self._running = False
