"""Minimalist Asymmetrical Bento Desktop UI (Strict White / Light Theme)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Deque, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from utils.logger import get_logger
from version import APP_NAME, __version__

logger = get_logger(__name__)

# Minimalist white / light Bento design tokens
BENTO_THEME: Dict[str, str] = {
    "canvas_bg": "#F8FAFC",       # soft off-white canvas
    "card_bg": "#FFFFFF",         # pure white card surface
    "card_alt_bg": "#F1F5F9",     # subtle light tint for nested pills
    "border": "#E2E8F0",          # hairline light border
    "text_primary": "#0F172A",    # crisp slate ink
    "text_secondary": "#64748B",  # muted slate
    "accent": "#2563EB",          # clean cobalt blue
    "accent_soft": "#EFF6FF",
    "success": "#16A34A",
    "success_soft": "#DCFCE7",
    "warning": "#D97706",
    "warning_soft": "#FEF3C7",
    "danger": "#DC2626",
    "danger_soft": "#FEE2E2",
}

# Asymmetrical Bento grid card geometry: (row, col, rowspan, colspan)
BENTO_LAYOUT: Dict[str, Tuple[int, int, int, int]] = {
    "camera_hero": (0, 0, 2, 2),     # 2x2 large hero card (left)
    "status_card": (0, 2, 1, 1),     # 1x1 tracking & voice card (top-right)
    "safety_card": (1, 2, 1, 1),     # 1x1 app profile & confirm gate (mid-right)
    "activity_wide": (2, 0, 1, 2),   # 1x2 wide recent intent feed (bottom-left)
    "controls_card": (2, 2, 1, 1),   # 1x1 quick toggles & actions (bottom-right)
}


@dataclass
class DashboardState:
    """Thread-safe state displayed across the Bento grid cards."""

    tracking_running: bool = False
    vision_active: bool = False
    gesture_label: str = "none"
    hold_progress: float = 0.0
    audio_mode: str = "idle"
    audio_level: float = 0.0
    active_app: str = "Default"
    confirm_action: Optional[str] = None
    confirm_deadline: Optional[float] = None
    recent_events: Deque[str] = field(default_factory=lambda: deque(maxlen=6))
    latest_frame_bgr: Optional[np.ndarray] = None


class BentoDashboard:
    """Minimalist white asymmetrical Bento UI for Virtual Mouse & Voice Control."""

    def __init__(
        self,
        on_toggle_tracking: Optional[Callable[[], bool]] = None,
        on_set_audio_mode: Optional[Callable[[str], None]] = None,
        on_confirm_gate: Optional[Callable[[bool], None]] = None,
        on_open_settings: Optional[Callable[[], None]] = None,
        on_open_cheat_sheet: Optional[Callable[[], None]] = None,
        on_quit: Optional[Callable[[], None]] = None,
        refresh_ms: int = 40,
    ) -> None:
        self.on_toggle_tracking = on_toggle_tracking
        self.on_set_audio_mode = on_set_audio_mode
        self.on_confirm_gate = on_confirm_gate
        self.on_open_settings = on_open_settings
        self.on_open_cheat_sheet = on_open_cheat_sheet
        self.on_quit = on_quit
        self.refresh_ms = refresh_ms

        self._lock = threading.Lock()
        self._state = DashboardState()
        self._stop_event = threading.Event()
        self._photo_ref = None

    def set_tracking_running(self, running: bool) -> None:
        with self._lock:
            self._state.tracking_running = running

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

    def set_audio_level(self, level: float) -> None:
        with self._lock:
            self._state.audio_level = max(0.0, min(1.0, float(level)))

    def set_active_app(self, app_name: str) -> None:
        with self._lock:
            self._state.active_app = app_name or "Default"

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

    def push_event(self, label: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            self._state.recent_events.appendleft(f"{stamp}  {label}")

    def push_frame(self, bgr_frame: Optional[np.ndarray]) -> None:
        with self._lock:
            self._state.latest_frame_bgr = bgr_frame

    def get_snapshot(self, now: Optional[float] = None) -> Dict[str, Any]:
        t = time.monotonic() if now is None else now
        with self._lock:
            confirm_rem: Optional[float] = None
            confirm_act = self._state.confirm_action
            if confirm_act and self._state.confirm_deadline is not None:
                rem = self._state.confirm_deadline - t
                if rem > 0:
                    confirm_rem = round(rem, 1)
                else:
                    confirm_act = None
                    self._state.confirm_action = None
                    self._state.confirm_deadline = None
            return {
                "tracking_running": self._state.tracking_running,
                "vision_active": self._state.vision_active,
                "gesture_label": self._state.gesture_label,
                "hold_progress": self._state.hold_progress,
                "audio_mode": self._state.audio_mode,
                "audio_level": self._state.audio_level,
                "active_app": self._state.active_app,
                "confirm_action": confirm_act,
                "confirm_remaining_sec": confirm_rem,
                "recent_events": list(self._state.recent_events),
                "has_frame": self._state.latest_frame_bgr is not None,
            }

    def request_close(self) -> None:
        self._stop_event.set()

    def run_blocking(self) -> bool:
        """Launch and run the minimalist white Bento dashboard window."""
        try:
            import tkinter as tk
            from tkinter import ttk
        except Exception as exc:
            logger.warning("Bento UI unavailable (tkinter missing: %s).", exc)
            return False

        self._stop_event.clear()
        root = tk.Tk()
        root.title(f"{APP_NAME} v{__version__}")
        root.geometry("980x650")
        root.minsize(860, 580)
        root.configure(bg=BENTO_THEME["canvas_bg"])

        header = tk.Frame(root, bg=BENTO_THEME["canvas_bg"], padx=20, pady=12)
        header.pack(fill="x")
        tk.Label(
            header,
            text=APP_NAME,
            bg=BENTO_THEME["canvas_bg"],
            fg=BENTO_THEME["text_primary"],
            font=("Segoe UI", 16, "bold"),
        ).pack(side="left")
        tk.Label(
            header,
            text=f"  v{__version__} · Hands-Free Control",
            bg=BENTO_THEME["canvas_bg"],
            fg=BENTO_THEME["text_secondary"],
            font=("Segoe UI", 10),
        ).pack(side="left", pady=(4, 0))

        toggle_btn = tk.Button(
            header,
            text="Stop Tracking",
            bg=BENTO_THEME["accent"],
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=14,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            command=self._handle_toggle_tracking,
        )
        toggle_btn.pack(side="right")

        grid_frame = tk.Frame(root, bg=BENTO_THEME["canvas_bg"], padx=20, pady=4)
        grid_frame.pack(fill="both", expand=True)
        grid_frame.grid_columnconfigure(0, weight=3, uniform="col")
        grid_frame.grid_columnconfigure(1, weight=3, uniform="col")
        grid_frame.grid_columnconfigure(2, weight=4, uniform="col")
        grid_frame.grid_rowconfigure(0, weight=3)
        grid_frame.grid_rowconfigure(1, weight=3)
        grid_frame.grid_rowconfigure(2, weight=2)

        def _make_card(key: str, title: str) -> tk.Frame:
            r, c, rs, cs = BENTO_LAYOUT[key]
            outer = tk.Frame(
                grid_frame,
                bg=BENTO_THEME["card_bg"],
                highlightbackground=BENTO_THEME["border"],
                highlightthickness=1,
                padx=14,
                pady=12,
            )
            outer.grid(row=r, column=c, rowspan=rs, columnspan=cs, sticky="nsew", padx=6, pady=6)
            tk.Label(
                outer,
                text=title.upper(),
                bg=BENTO_THEME["card_bg"],
                fg=BENTO_THEME["text_secondary"],
                font=("Segoe UI", 8, "bold"),
            ).pack(anchor="w", pady=(0, 8))
            return outer

        hero = _make_card("camera_hero", "Live Hand Tracking")
        cam_label = tk.Label(
            hero,
            text="Waiting for webcam feed...",
            bg=BENTO_THEME["card_alt_bg"],
            fg=BENTO_THEME["text_secondary"],
            font=("Segoe UI", 10),
        )
        cam_label.pack(fill="both", expand=True)

        status_card = _make_card("status_card", "Live Status")
        gesture_badge = tk.Label(
            status_card,
            text="PAUSED",
            bg=BENTO_THEME["warning_soft"],
            fg=BENTO_THEME["warning"],
            font=("Segoe UI", 11, "bold"),
            padx=10,
            pady=4,
        )
        gesture_badge.pack(anchor="w")

        gesture_detail = tk.Label(
            status_card,
            text="Gesture: none",
            bg=BENTO_THEME["card_bg"],
            fg=BENTO_THEME["text_primary"],
            font=("Segoe UI", 10),
        )
        gesture_detail.pack(anchor="w", pady=(8, 4))

        hold_bar = ttk.Progressbar(status_card, length=200, mode="determinate", maximum=100)
        hold_bar.pack(fill="x", pady=(0, 10))

        mode_row = tk.Frame(status_card, bg=BENTO_THEME["card_bg"])
        mode_row.pack(fill="x")
        mode_buttons: Dict[str, tk.Button] = {}
        for mode_name in ("idle", "command", "dictation"):
            btn = tk.Button(
                mode_row,
                text=mode_name.capitalize(),
                bg=BENTO_THEME["card_alt_bg"],
                fg=BENTO_THEME["text_primary"],
                relief="flat",
                padx=8,
                pady=4,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
                command=lambda m=mode_name: self._handle_mode_click(m),
            )
            btn.pack(side="left", padx=(0, 6))
            mode_buttons[mode_name] = btn

        mic_row = tk.Frame(status_card, bg=BENTO_THEME["card_bg"])
        mic_row.pack(fill="x", pady=(8, 0))
        tk.Label(
            mic_row,
            text="Mic",
            bg=BENTO_THEME["card_bg"],
            fg=BENTO_THEME["text_secondary"],
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(0, 6))
        mic_vu_bar = ttk.Progressbar(mic_row, length=160, mode="determinate", maximum=100)
        mic_vu_bar.pack(side="left", fill="x", expand=True)

        safety_card = _make_card("safety_card", "Context & Safety Gate")
        app_label = tk.Label(
            safety_card,
            text="Active App: Default",
            bg=BENTO_THEME["card_alt_bg"],
            fg=BENTO_THEME["text_primary"],
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=4,
        )
        app_label.pack(anchor="w", fill="x")

        gate_label = tk.Label(
            safety_card,
            text="Gate Ready — Destructive actions protected",
            bg=BENTO_THEME["card_bg"],
            fg=BENTO_THEME["text_secondary"],
            font=("Segoe UI", 9),
            wraplength=240,
            justify="left",
        )
        gate_label.pack(anchor="w", pady=(10, 6))

        gate_btn_row = tk.Frame(safety_card, bg=BENTO_THEME["card_bg"])
        tk.Button(
            gate_btn_row,
            text="Confirm",
            bg=BENTO_THEME["danger"],
            fg="#FFFFFF",
            relief="flat",
            padx=10,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            command=lambda: self._handle_confirm_click(True),
        ).pack(side="left", padx=(0, 6))
        tk.Button(
            gate_btn_row,
            text="Cancel",
            bg=BENTO_THEME["card_alt_bg"],
            fg=BENTO_THEME["text_primary"],
            relief="flat",
            padx=10,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            command=lambda: self._handle_confirm_click(False),
        ).pack(side="left")

        activity_card = _make_card("activity_wide", "Recent Activity")
        events_label = tk.Label(
            activity_card,
            text="No actions executed yet. Hold Open Palm (0.5s) to activate.",
            bg=BENTO_THEME["card_bg"],
            fg=BENTO_THEME["text_primary"],
            font=("Consolas", 9),
            justify="left",
            anchor="nw",
        )
        events_label.pack(fill="both", expand=True)

        controls_card = _make_card("controls_card", "Quick Actions")
        if self.on_open_settings is not None:
            tk.Button(
                controls_card,
                text="Settings & Calibration...",
                bg=BENTO_THEME["card_alt_bg"],
                fg=BENTO_THEME["text_primary"],
                relief="flat",
                pady=6,
                font=("Segoe UI", 9),
                cursor="hand2",
                command=self.on_open_settings,
            ).pack(fill="x", pady=(0, 6))
        if self.on_open_cheat_sheet is not None:
            tk.Button(
                controls_card,
                text="Gesture & Voice Cheat Sheet",
                bg=BENTO_THEME["card_alt_bg"],
                fg=BENTO_THEME["text_primary"],
                relief="flat",
                pady=6,
                font=("Segoe UI", 9),
                cursor="hand2",
                command=self.on_open_cheat_sheet,
            ).pack(fill="x")

        def _on_wm_close() -> None:
            self._stop_event.set()
            if self.on_quit is not None:
                self.on_quit()
            root.destroy()

        root.protocol("WM_DELETE_WINDOW", _on_wm_close)

        def _tick() -> None:
            if self._stop_event.is_set():
                root.destroy()
                return

            snap = self.get_snapshot()
            toggle_btn.configure(
                text="Stop Tracking" if snap["tracking_running"] else "Start Tracking",
                bg=BENTO_THEME["accent"] if snap["tracking_running"] else BENTO_THEME["success"],
            )

            if snap["vision_active"]:
                gesture_badge.configure(
                    text="ACTIVE",
                    bg=BENTO_THEME["success_soft"],
                    fg=BENTO_THEME["success"],
                )
            else:
                gesture_badge.configure(
                    text="PAUSED (Open Palm 0.5s)",
                    bg=BENTO_THEME["warning_soft"],
                    fg=BENTO_THEME["warning"],
                )

            gesture_detail.configure(text=f"Gesture: {snap['gesture_label']}")
            hold_bar["value"] = int(snap["hold_progress"] * 100)
            mic_vu_bar["value"] = int(snap["audio_level"] * 100)

            cur_mode = snap["audio_mode"]
            for m_name, btn in mode_buttons.items():
                is_sel = m_name == cur_mode
                btn.configure(
                    bg=BENTO_THEME["accent"] if is_sel else BENTO_THEME["card_alt_bg"],
                    fg="#FFFFFF" if is_sel else BENTO_THEME["text_primary"],
                )

            app_label.configure(text=f"Active App: {snap['active_app']}")

            if snap["confirm_action"]:
                act = str(snap["confirm_action"]).replace("_", " ").upper()
                rem = snap.get("confirm_remaining_sec")
                timer = f" ({rem:.1f}s)" if rem is not None else ""
                gate_label.configure(
                    text=f"CONFIRM {act}{timer}\nSay YES or Left-Click",
                    fg=BENTO_THEME["danger"],
                )
                if not gate_btn_row.winfo_ismapped():
                    gate_btn_row.pack(anchor="w")
            else:
                gate_label.configure(
                    text="Gate Ready — Destructive actions protected",
                    fg=BENTO_THEME["text_secondary"],
                )
                if gate_btn_row.winfo_ismapped():
                    gate_btn_row.pack_forget()

            events = snap["recent_events"]
            if events:
                events_label.configure(text="\n".join(events))

            with self._lock:
                frame = self._state.latest_frame_bgr

            if frame is not None and snap["tracking_running"]:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                target_w = max(320, cam_label.winfo_width() or 520)
                target_h = max(240, cam_label.winfo_height() or 360)
                pil_img = Image.fromarray(rgb)
                pil_img.thumbnail((target_w, target_h))
                self._photo_ref = ImageTk.PhotoImage(pil_img, master=root)
                cam_label.configure(image=self._photo_ref, text="")
            else:
                cam_label.configure(
                    image="",
                    text="Tracking paused — click Start Tracking above."
                    if not snap["tracking_running"]
                    else "Waiting for webcam feed...",
                )

            root.after(self.refresh_ms, _tick)

        root.after(40, _tick)
        root.mainloop()
        return True

    def _handle_toggle_tracking(self) -> None:
        if self.on_toggle_tracking is not None:
            running = bool(self.on_toggle_tracking())
            self.set_tracking_running(running)

    def _handle_mode_click(self, mode_name: str) -> None:
        if self.on_set_audio_mode is not None:
            self.on_set_audio_mode(mode_name)

    def _handle_confirm_click(self, approved: bool) -> None:
        if self.on_confirm_gate is not None:
            self.on_confirm_gate(approved)
