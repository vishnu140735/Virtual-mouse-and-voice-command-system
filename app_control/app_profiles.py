"""M10: Windows Application Profile Registry.

Detects the currently focused Windows application and returns its
profile — a set of tuned parameters and shortcut overrides used by
the OS Action Executor to deliver context-appropriate commands.

Profile lookup is O(1) via executable name matching. Falls back to
the DEFAULT profile for any unknown application.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from utils.logger import get_logger

logger = get_logger(__name__)

try:
    import pywinauto
    from pywinauto import Desktop
    _PYWINAUTO_AVAILABLE = True
except ImportError:
    _PYWINAUTO_AVAILABLE = False


# ---------------------------------------------------------------------------
# App Profile dataclass
# ---------------------------------------------------------------------------

@dataclass
class AppProfile:
    """Per-application tuning parameters for the action executor."""

    name: str                           # human-readable label

    # Scroll tuning
    scroll_lines: int = 3               # lines per scroll gesture/command
    scroll_pixels: int = 120            # px for smooth scroll (future use)
    horizontal_scroll_chars: int = 5    # chars per horizontal scroll

    # Keyboard shortcut overrides (action_name → hotkey tuple)
    # Keys must be valid pyautogui.hotkey() arguments
    shortcuts: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    # Confirm before executing these actions in this app
    requires_confirm: Tuple[str, ...] = ()

    # Whether this app accepts direct text injection (vs. clipboard paste)
    supports_direct_type: bool = True


# ---------------------------------------------------------------------------
# Built-in profiles
# ---------------------------------------------------------------------------

def _shortcuts(**kw: Tuple[str, ...]) -> Dict[str, Tuple[str, ...]]:
    return dict(kw)


# Default profile — works for most Windows apps
DEFAULT_PROFILE = AppProfile(
    name="Default",
    scroll_lines=3,
    shortcuts=_shortcuts(
        undo=("ctrl", "z"),
        redo=("ctrl", "y"),
        copy=("ctrl", "c"),
        paste=("ctrl", "v"),
        cut=("ctrl", "x"),
        select_all=("ctrl", "a"),
        close_window=("alt", "f4"),
        minimize=("win", "down"),
        maximize=("win", "up"),
        new_tab=("ctrl", "t"),
        switch_tab_next=("ctrl", "tab"),
        switch_tab_prev=("ctrl", "shift", "tab"),
        screenshot=("win", "shift", "s"),
    ),
    requires_confirm=("close_window",),
)

# Chrome / Edge / Brave
BROWSER_PROFILE = AppProfile(
    name="Browser",
    scroll_lines=5,
    shortcuts=_shortcuts(
        undo=("ctrl", "z"),
        redo=("ctrl", "y"),
        copy=("ctrl", "c"),
        paste=("ctrl", "v"),
        cut=("ctrl", "x"),
        select_all=("ctrl", "a"),
        close_window=("ctrl", "w"),
        minimize=("win", "down"),
        maximize=("win", "up"),
        new_tab=("ctrl", "t"),
        switch_tab_next=("ctrl", "tab"),
        switch_tab_prev=("ctrl", "shift", "tab"),
        screenshot=("win", "shift", "s"),
        reload=("ctrl", "r"),
        address_bar=("ctrl", "l"),
    ),
    requires_confirm=(),           # browser tabs easy to reopen
    supports_direct_type=True,
)

# VS Code
VSCODE_PROFILE = AppProfile(
    name="VS Code",
    scroll_lines=4,
    shortcuts=_shortcuts(
        undo=("ctrl", "z"),
        redo=("ctrl", "shift", "z"),
        copy=("ctrl", "c"),
        paste=("ctrl", "v"),
        cut=("ctrl", "x"),
        select_all=("ctrl", "a"),
        close_window=("ctrl", "w"),
        new_tab=("ctrl", "n"),
        switch_tab_next=("ctrl", "tab"),
        switch_tab_prev=("ctrl", "shift", "tab"),
        screenshot=("win", "shift", "s"),
        command_palette=("ctrl", "shift", "p"),
        terminal=("ctrl", "grave"),
        save=("ctrl", "s"),
    ),
    requires_confirm=(),
    supports_direct_type=True,
)

# Windows Notepad / WordPad / generic text editors
EDITOR_PROFILE = AppProfile(
    name="Text Editor",
    scroll_lines=3,
    shortcuts=_shortcuts(
        undo=("ctrl", "z"),
        redo=("ctrl", "y"),
        copy=("ctrl", "c"),
        paste=("ctrl", "v"),
        cut=("ctrl", "x"),
        select_all=("ctrl", "a"),
        close_window=("alt", "f4"),
        new_tab=("ctrl", "n"),
        save=("ctrl", "s"),
        screenshot=("win", "shift", "s"),
    ),
    requires_confirm=("close_window",),
    supports_direct_type=True,
)

# Windows Media Player / VLC / Spotify
MEDIA_PROFILE = AppProfile(
    name="Media Player",
    scroll_lines=2,
    shortcuts=_shortcuts(
        play_pause=("space",),
        volume_up=("ctrl", "up"),
        volume_down=("ctrl", "down"),
        mute=("ctrl", "m"),
        close_window=("alt", "f4"),
        screenshot=("win", "shift", "s"),
    ),
    requires_confirm=("close_window",),
    supports_direct_type=False,
)

# Windows File Explorer
EXPLORER_PROFILE = AppProfile(
    name="File Explorer",
    scroll_lines=3,
    shortcuts=_shortcuts(
        copy=("ctrl", "c"),
        paste=("ctrl", "v"),
        cut=("ctrl", "x"),
        select_all=("ctrl", "a"),
        undo=("ctrl", "z"),
        new_tab=("ctrl", "t"),
        close_window=("ctrl", "w"),
        switch_tab_next=("ctrl", "tab"),
        switch_tab_prev=("ctrl", "shift", "tab"),
        screenshot=("win", "shift", "s"),
        delete=("delete",),
    ),
    requires_confirm=("close_window", "delete"),
    supports_direct_type=False,
)


# ---------------------------------------------------------------------------
# Executable → Profile mapping
# ---------------------------------------------------------------------------

# Maps lowercase exe basename patterns (regex) → profile
_EXE_PROFILE_MAP: list[tuple[re.Pattern, AppProfile]] = [
    (re.compile(r"chrome|msedge|brave|firefox|opera"), BROWSER_PROFILE),
    (re.compile(r"code|code - insiders"),              VSCODE_PROFILE),
    (re.compile(r"notepad|wordpad|gedit"),             EDITOR_PROFILE),
    (re.compile(r"vlc|wmplayer|spotify|mpc|mpv"),      MEDIA_PROFILE),
    (re.compile(r"explorer"),                          EXPLORER_PROFILE),
]


# ---------------------------------------------------------------------------
# Profile Registry
# ---------------------------------------------------------------------------

class AppProfileRegistry:
    """Detects the focused Windows app and returns its AppProfile.

    Uses pywinauto to query the foreground window; falls back gracefully
    if pywinauto is unavailable (e.g., in unit tests or CI).
    """

    def __init__(self, profiles_config: Optional[Dict[str, Any]] = None) -> None:
        self._cache: Dict[str, AppProfile] = {}
        self._custom_patterns: List[Tuple[re.Pattern, AppProfile]] = []
        if profiles_config:
            self.load_from_config(profiles_config)

    def load_from_config(self, profiles_config: Dict[str, Any]) -> None:
        """Load or override application profiles from YAML config."""
        for key, cfg in profiles_config.items():
            if not isinstance(cfg, dict):
                continue
            pattern_str = str(cfg.get("pattern", key))
            shortcuts = {
                act: tuple(str(k) for k in keys)
                for act, keys in (cfg.get("shortcuts") or {}).items()
            }
            profile = AppProfile(
                name=str(cfg.get("name", key)),
                scroll_lines=int(cfg.get("scroll_lines", 3)),
                scroll_pixels=int(cfg.get("scroll_pixels", 120)),
                horizontal_scroll_chars=int(cfg.get("horizontal_scroll_chars", 5)),
                shortcuts={**DEFAULT_PROFILE.shortcuts, **shortcuts},
                requires_confirm=tuple(cfg.get("requires_confirm") or ()),
                supports_direct_type=bool(cfg.get("supports_direct_type", True)),
            )
            try:
                self._custom_patterns.append((re.compile(pattern_str, re.IGNORECASE), profile))
            except re.error as exc:
                logger.warning("Invalid regex pattern '%s' in profile '%s': %s", pattern_str, key, exc)

    def _resolve_profile(self, exe_name: str) -> AppProfile:
        lower = exe_name.lower().removesuffix(".exe")
        for pattern, profile in self._custom_patterns:
            if pattern.search(lower):
                return profile
        for pattern, profile in _EXE_PROFILE_MAP:
            if pattern.search(lower):
                return profile
        return DEFAULT_PROFILE

    def get_active_profile(self) -> AppProfile:
        """Return the AppProfile for the currently focused application."""
        exe = self._get_foreground_exe()
        if exe in self._cache:
            return self._cache[exe]
        profile = self._resolve_profile(exe)
        self._cache[exe] = profile
        return profile

    def _get_foreground_exe(self) -> str:
        """Return the foreground window's process executable name, or 'unknown'."""
        if not _PYWINAUTO_AVAILABLE:
            return "unknown"
        try:
            desk = Desktop(backend="uia")
            win = desk.get_active()
            return win.element_info.process_id and self._pid_to_exe(win) or "unknown"
        except Exception as exc:
            logger.debug("Foreground app lookup unavailable (%s); using Default profile.", exc)
            return "unknown"

    @staticmethod
    def _pid_to_exe(win) -> str:
        try:
            import psutil
            proc = psutil.Process(win.process_id())
            return proc.name()
        except Exception as exc:
            logger.debug("Foreground app lookup unavailable (%s); using Default profile.", exc)
            return "unknown"

    # ------------------------------------------------------------------
    # Test / override helpers
    # ------------------------------------------------------------------

    def register(self, exe_pattern: str, profile: AppProfile) -> None:
        """Register a custom exe→profile mapping at runtime."""
        self._cache[exe_pattern.lower()] = profile

    def get_profile_for_exe(self, exe_name: str) -> AppProfile:
        """Directly resolve a profile by exe name (useful for tests)."""
        lower = exe_name.lower()
        if lower in self._cache:
            return self._cache[lower]
        return self._resolve_profile(exe_name)
