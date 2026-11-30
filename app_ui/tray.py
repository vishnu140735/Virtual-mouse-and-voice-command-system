"""Windows System Tray Icon with Start, Stop, Setup Wizard, and Quit controls."""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Callable, Optional

from PIL import Image, ImageDraw

from utils.logger import get_logger
from version import APP_NAME, __version__

logger = get_logger(__name__)

try:
    import pystray
    from pystray import Menu, MenuItem
    _PYSTRAY_AVAILABLE = True
except ImportError:
    _PYSTRAY_AVAILABLE = False


def build_tray_icon_image(running: bool = True, size: int = 64) -> Image.Image:
    """Generate a crisp status icon (green = running, amber = stopped)."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    fill = (34, 197, 94, 255) if running else (245, 158, 11, 255)
    outline = (255, 255, 255, 230)
    margin = 4
    draw.ellipse((margin, margin, size - margin, size - margin), fill=fill, outline=outline, width=3)

    # Inner pointer dot
    c = size // 2
    r = size // 6
    draw.ellipse((c - r, c - r, c + r, c + r), fill=(255, 255, 255, 255))
    return img


class TrayController:
    """Manages the Windows system tray icon and Start/Stop/Quit lifecycle."""

    def __init__(
        self,
        on_start: Callable[[], bool],
        on_stop: Callable[[], None],
        on_quit: Callable[[], None],
        on_wizard: Optional[Callable[[], None]] = None,
        on_settings: Optional[Callable[[], None]] = None,
        on_cheat_sheet: Optional[Callable[[], None]] = None,
        on_toggle_autostart: Optional[Callable[[bool], None]] = None,
        autostart_checked: Optional[Callable[[], bool]] = None,
        on_check_updates: Optional[Callable[[], None]] = None,
        log_dir: Path | str = "logs",
    ) -> None:
        self.on_start = on_start
        self.on_stop = on_stop
        self.on_quit = on_quit
        self.on_wizard = on_wizard
        self.on_settings = on_settings
        self.on_cheat_sheet = on_cheat_sheet
        self.on_toggle_autostart = on_toggle_autostart
        self.autostart_checked = autostart_checked
        self.on_check_updates = on_check_updates
        self.log_dir = Path(log_dir)

        self.is_running: bool = False
        self._icon = None
        self._lock = threading.Lock()

    def start_engine(self) -> bool:
        """Start tracking/audio engine and update tray status."""
        with self._lock:
            if self.is_running:
                return True
            ok = bool(self.on_start())
            self.is_running = ok
            self._refresh_icon()
            logger.info("Tray start_engine -> running=%s", self.is_running)
            return ok

    def stop_engine(self) -> None:
        """Pause tracking/audio engine and update tray status."""
        with self._lock:
            if not self.is_running:
                return
            self.on_stop()
            self.is_running = False
            self._refresh_icon()
            logger.info("Tray stop_engine -> running=False")

    def open_logs_folder(self) -> None:
        """Open the logs folder in Windows Explorer."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(self.log_dir.resolve()))
        except Exception as exc:
            logger.warning("Could not open logs directory: %s", exc)

    def quit_app(self) -> None:
        """Stop engine, tear down tray icon, and trigger quit callback."""
        self.stop_engine()
        self.on_quit()
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:
                pass

    def _refresh_icon(self) -> None:
        if self._icon is None:
            return
        state_label = "Running" if self.is_running else "Stopped"
        self._icon.title = f"{APP_NAME} v{__version__} ({state_label})"
        self._icon.icon = build_tray_icon_image(running=self.is_running)
        try:
            self._icon.update_menu()
        except Exception:
            pass

    def run_blocking(self, start_immediately: bool = True) -> None:
        """Create and run the system tray icon loop (blocks until Quit)."""
        if not _PYSTRAY_AVAILABLE:
            logger.warning("pystray not installed; tray icon unavailable.")
            if start_immediately:
                self.start_engine()
            return

        if start_immediately:
            self.start_engine()

        menu_items = [
            MenuItem(
                "Start Tracking",
                lambda icon, item: self.start_engine(),
                enabled=lambda item: not self.is_running,
            ),
            MenuItem(
                "Stop Tracking",
                lambda icon, item: self.stop_engine(),
                enabled=lambda item: self.is_running,
            ),
            Menu.SEPARATOR,
        ]
        if self.on_settings is not None:
            menu_items.append(
                MenuItem("Settings & Calibration...", lambda icon, item: self.on_settings())
            )
        if self.on_cheat_sheet is not None:
            menu_items.append(
                MenuItem("Gesture & Voice Cheat Sheet", lambda icon, item: self.on_cheat_sheet())
            )
        if self.on_wizard is not None:
            menu_items.append(
                MenuItem("Run Setup Wizard", lambda icon, item: self.on_wizard())
            )
        if self.on_toggle_autostart is not None and self.autostart_checked is not None:
            menu_items.append(
                MenuItem(
                    "Start on Windows Login",
                    lambda icon, item: self.on_toggle_autostart(not self.autostart_checked()),
                    checked=lambda item: self.autostart_checked(),
                )
            )
        if self.on_check_updates is not None:
            menu_items.append(
                MenuItem("Check for Updates", lambda icon, item: self.on_check_updates())
            )
        menu_items.extend([
            MenuItem("Open Logs Folder", lambda icon, item: self.open_logs_folder()),
            Menu.SEPARATOR,
            MenuItem("Quit", lambda icon, item: self.quit_app()),
        ])

        state_label = "Running" if self.is_running else "Stopped"
        self._icon = pystray.Icon(
            APP_NAME,
            icon=build_tray_icon_image(running=self.is_running),
            title=f"{APP_NAME} v{__version__} ({state_label})",
            menu=Menu(*menu_items),
        )
        logger.info("System tray icon started (%s v%s).", APP_NAME, __version__)
        self._icon.run()
