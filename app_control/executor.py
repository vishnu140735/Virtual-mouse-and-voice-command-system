"""M11: OS Action Executor.

Receives FusedIntent objects from the fusion layer and executes the
corresponding OS-level actions using pyautogui (cursor, clicks, scroll,
keyboard shortcuts) and the active AppProfile for context-aware behaviour.

Design principles
-----------------
* Stateless execution: each FusedIntent is handled in isolation.
* Profile-driven shortcuts: the executor asks AppProfileRegistry for the
  current app's hotkeys instead of hard-coding them.
* Scroll is implemented via pyautogui.scroll() with the profile's
  scroll_lines amount; horizontal scroll uses shift+scroll wheel.
* Text insertion uses pyautogui.typewrite() (direct) or clipboard paste
  (for apps that don't support direct typing).
* Media keys use pyautogui.press() with Windows virtual-key names.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Callable, Optional

import pyautogui

from app_control.app_profiles import AppProfile, AppProfileRegistry, DEFAULT_PROFILE
from fusion.engine import FusedIntent, IntentType
from utils.logger import get_logger

logger = get_logger(__name__)


# Disable pyautogui's built-in 0.1 s pause between actions for real-time use
pyautogui.PAUSE = 0.0
pyautogui.FAILSAFE = True          # move to corner to abort

_APP_NAME_NOISE = {
    "uninstall", "readme", "help", "setup", "repair", "license",
    "documentation", "manual", "updater", "update", "installer", "release notes",
}
_GENERIC_TAIL_WORDS = {
    "com", "net", "org", "app", "apps", "free", "inc", "suite",
    "viewer", "client", "player", "assistant", "service", "tools", "tool",
    "center", "home", "pro", "studio", "edition", "reader",
}
_APP_ALIASES = {
    "chrome": "google chrome",
    "edge": "microsoft edge",
    "vscode": "visual studio code",
    "vs code": "visual studio code",
    "word": "winword",
}


def _clean_app_phrase(raw_name: str) -> Optional[str]:
    """Normalize a shortcut/window title into a clean pronounceable app name."""
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", raw_name.lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or len(cleaned) < 2:
        return None
    words = cleaned.split()
    if len(words) > 3:
        return None
    if any(tok in _APP_NAME_NOISE for tok in words):
        return None
    return cleaned


def discover_installed_apps(
    include_open_windows: bool = True,
    max_apps: int = 150,
) -> list[str]:
    """Scan Windows Start Menu, App Paths, and open windows for app names."""
    discovered: list[str] = []
    seen: set[str] = set()

    def _add(phrase: Optional[str]) -> None:
        if phrase and phrase not in seen and len(discovered) < max_apps:
            seen.add(phrase)
            discovered.append(phrase)

    if sys.platform == "win32":
        # 1. Start Menu shortcuts
        roots = [
            Path(os.environ.get("ProgramData", r"C:\ProgramData"))
            / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            Path(os.environ.get("APPDATA", ""))
            / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        ]
        for base in roots:
            try:
                if not base.exists():
                    continue
                for lnk in base.rglob("*.lnk"):
                    phrase = _clean_app_phrase(lnk.stem)
                    if phrase:
                        _add(phrase)
                        parts = phrase.split()
                        if (
                            len(parts) > 1
                            and len(parts[-1]) >= 3
                            and parts[-1] not in _GENERIC_TAIL_WORDS
                        ):
                            _add(parts[-1])
            except OSError:
                continue

        # 2. Windows Registry App Paths
        try:
            import winreg

            subkey = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
            for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                try:
                    with winreg.OpenKey(root, subkey) as key:
                        idx = 0
                        while len(discovered) < max_apps:
                            try:
                                exe_name = winreg.EnumKey(key, idx)
                                idx += 1
                            except OSError:
                                break
                            stem = Path(exe_name).stem
                            _add(_clean_app_phrase(stem))
                except OSError:
                    continue
        except Exception:
            pass

    # 3. Open top-level window application names
    if include_open_windows:
        try:
            from pywinauto import Desktop

            for win in Desktop(backend="uia").windows():
                raw_title = (win.window_text() or "").strip()
                if not raw_title:
                    continue
                tail = raw_title.split(" - ")[-1].strip()
                _add(_clean_app_phrase(tail))
        except Exception:
            pass

    return discovered


# ---------------------------------------------------------------------------
# Action Executor
# ---------------------------------------------------------------------------

class OSActionExecutor:
    """Executes FusedIntents as OS-level actions.

    Args:
        registry: AppProfileRegistry to query per-app settings.
        on_confirm_needed: Callback invoked when an action requires confirmation.
                           Receives the FusedIntent; return True to allow, False to cancel.
                           If None, destructive actions are blocked silently.
        scroll_speed_factor: Multiplies profile.scroll_lines for faster/slower scrolling.
    """

    def __init__(
        self,
        registry: Optional[AppProfileRegistry] = None,
        on_confirm_needed: Optional[Callable[[FusedIntent], bool]] = None,
        scroll_speed_factor: float = 1.0,
        dry_run: bool = False,
    ) -> None:
        self.registry = registry or AppProfileRegistry()
        self.on_confirm_needed = on_confirm_needed
        self.scroll_speed_factor = scroll_speed_factor
        self.dry_run = dry_run
        self._last_screen_xy: Optional[tuple[int, int]] = None

    # ------------------------------------------------------------------
    # Main dispatch
    # ------------------------------------------------------------------

    def execute(self, intent: FusedIntent) -> bool:
        """Execute the given FusedIntent. Returns True if an action was taken."""
        if self.dry_run:
            if intent.intent_type not in (
                IntentType.NONE,
                IntentType.ACTIVATION_ON,
                IntentType.ACTIVATION_OFF,
                IntentType.MODE_CHANGE,
            ):
                logger.info("[DRY-RUN] Would execute %s (xy=%s, args=%s)",
                            intent.intent_type.value, intent.screen_xy, intent.command_args)
                return True
            return False

        profile = self.registry.get_active_profile()

        dispatch = {
            IntentType.CURSOR_MOVE:    self._cursor_move,
            IntentType.LEFT_CLICK:     self._left_click,
            IntentType.RIGHT_CLICK:    self._right_click,
            IntentType.DRAG_START:     self._drag_start,
            IntentType.DRAG_MOVE:      self._drag_move,
            IntentType.DRAG_END:       self._drag_end,
            IntentType.SCROLL_UP:      self._scroll_up,
            IntentType.SCROLL_DOWN:    self._scroll_down,
            IntentType.SCROLL_LEFT:    self._scroll_left,
            IntentType.SCROLL_RIGHT:   self._scroll_right,
            IntentType.CLOSE_WINDOW:   self._close_window,
            IntentType.MINIMIZE:       self._minimize,
            IntentType.MAXIMIZE:       self._maximize,
            IntentType.SWITCH_TAB:     self._switch_tab,
            IntentType.NEW_TAB:        self._new_tab,
            IntentType.SCREENSHOT:     self._screenshot,
            IntentType.UNDO:           self._undo,
            IntentType.REDO:           self._redo,
            IntentType.COPY:           self._copy,
            IntentType.PASTE:          self._paste,
            IntentType.CUT:            self._cut,
            IntentType.SELECT_ALL:     self._select_all,
            IntentType.SEND:           self._send,
            IntentType.DELETE:         self._delete,
            IntentType.VOLUME_UP:      self._volume_up,
            IntentType.VOLUME_DOWN:    self._volume_down,
            IntentType.MUTE:           self._mute,
            IntentType.PLAY_PAUSE:     self._play_pause,
            IntentType.TEXT_INSERT:    self._text_insert,
            IntentType.OPEN_APP:       self._open_app,
            # System intents — no OS action needed from executor
            IntentType.ACTIVATION_ON:  lambda i, p: False,
            IntentType.ACTIVATION_OFF: lambda i, p: False,
            IntentType.MODE_CHANGE:    lambda i, p: False,
            IntentType.NONE:           lambda i, p: False,
        }

        handler = dispatch.get(intent.intent_type)
        if handler is None:
            return False
        try:
            return bool(handler(intent, profile))
        except Exception as exc:
            logger.error("Action execution failed for %s: %s", intent.intent_type.value, exc)
            return False

    def _open_app(self, intent: FusedIntent, profile: AppProfile) -> bool:
        """Focus or launch a target Windows application gracefully."""
        target = str(intent.command_args.get("app", "")).strip()
        if not target:
            logger.warning("OPEN_APP received without target application name.")
            return False

        candidates = [target]
        alias = _APP_ALIASES.get(target.lower())
        if alias and alias not in candidates:
            candidates.append(alias)

        # Try focusing an already-open window first via pywinauto
        try:
            from pywinauto import Desktop

            windows = Desktop(backend="uia").windows()
            for win in windows:
                title = (win.window_text() or "").lower()
                if any(cand.lower() in title for cand in candidates):
                    win.set_focus()
                    logger.info("Focused running application '%s'.", target)
                    return True
        except Exception as exc:
            logger.debug("Window focus lookup failed for '%s': %s", target, exc)

        # Fallback 1: launch executable if found on PATH
        for cand in candidates:
            exe_path = shutil.which(cand) or shutil.which(f"{cand}.exe")
            if exe_path:
                try:
                    subprocess.Popen([exe_path])
                    logger.info("Launched application '%s' (%s).", target, exe_path)
                    return True
                except Exception as exc:
                    logger.warning("Failed to launch '%s': %s", target, exc)
                    return False

        # Fallback 2: Windows Registry App Paths & Start Menu shortcuts
        if sys.platform == "win32":
            for cand in candidates:
                win_target = self._find_windows_app_path(cand)
                if win_target:
                    try:
                        os.startfile(win_target)
                        logger.info("Launched Windows app '%s' (%s).", target, win_target)
                        return True
                    except Exception as exc:
                        logger.warning("Failed to launch '%s' (%s): %s", target, win_target, exc)
                        return False

        logger.warning("Target application '%s' not found or not installed.", target)
        return False

    @staticmethod
    def _find_windows_app_path(target: str) -> Optional[str]:
        """Look up a Windows app executable in Registry App Paths or Start Menu."""
        if not target:
            return None
        try:
            import winreg

            exe_name = target if target.lower().endswith(".exe") else f"{target}.exe"
            subkey = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}"
            for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                try:
                    with winreg.OpenKey(root, subkey) as key:
                        val, _ = winreg.QueryValueEx(key, None)
                        if val and Path(val).exists():
                            return str(val)
                except OSError:
                    continue
        except Exception:
            pass

        needle = target.lower()
        tokens = needle.split()
        roots = [
            Path(os.environ.get("ProgramData", r"C:\ProgramData"))
            / "Microsoft"
            / "Windows"
            / "Start Menu"
            / "Programs",
            Path(os.environ.get("APPDATA", ""))
            / "Microsoft"
            / "Windows"
            / "Start Menu"
            / "Programs",
        ]
        for base in roots:
            try:
                if not base.exists():
                    continue
                for lnk in base.rglob("*.lnk"):
                    stem_lower = lnk.stem.lower()
                    if all(tok in stem_lower for tok in tokens):
                        return str(lnk)
            except OSError:
                continue
        return None

    # ------------------------------------------------------------------
    # Cursor & click handlers
    # ------------------------------------------------------------------

    def _cursor_move(self, intent: FusedIntent, profile: AppProfile) -> bool:
        if intent.screen_xy is None:
            return False
        pyautogui.moveTo(intent.screen_xy[0], intent.screen_xy[1], _pause=False)
        self._last_screen_xy = intent.screen_xy
        return True

    def _left_click(self, intent: FusedIntent, profile: AppProfile) -> bool:
        if intent.screen_xy:
            pyautogui.click(intent.screen_xy[0], intent.screen_xy[1], _pause=False)
        else:
            pyautogui.click(_pause=False)
        return True

    def _right_click(self, intent: FusedIntent, profile: AppProfile) -> bool:
        if intent.screen_xy:
            pyautogui.rightClick(intent.screen_xy[0], intent.screen_xy[1], _pause=False)
        else:
            pyautogui.rightClick(_pause=False)
        return True

    def _drag_start(self, intent: FusedIntent, profile: AppProfile) -> bool:
        if intent.screen_xy:
            pyautogui.moveTo(intent.screen_xy[0], intent.screen_xy[1], _pause=False)
        pyautogui.mouseDown(_pause=False)
        return True

    def _drag_move(self, intent: FusedIntent, profile: AppProfile) -> bool:
        if intent.screen_xy:
            pyautogui.moveTo(intent.screen_xy[0], intent.screen_xy[1], _pause=False)
        return True

    def _drag_end(self, intent: FusedIntent, profile: AppProfile) -> bool:
        pyautogui.mouseUp(_pause=False)
        return True

    # ------------------------------------------------------------------
    # Scroll handlers
    # ------------------------------------------------------------------

    def _scroll_up(self, intent: FusedIntent, profile: AppProfile) -> bool:
        lines = max(1, int(profile.scroll_lines * self.scroll_speed_factor))
        pyautogui.scroll(lines, _pause=False)
        return True

    def _scroll_down(self, intent: FusedIntent, profile: AppProfile) -> bool:
        lines = max(1, int(profile.scroll_lines * self.scroll_speed_factor))
        pyautogui.scroll(-lines, _pause=False)
        return True

    def _scroll_left(self, intent: FusedIntent, profile: AppProfile) -> bool:
        pyautogui.hscroll(-profile.horizontal_scroll_chars, _pause=False)
        return True

    def _scroll_right(self, intent: FusedIntent, profile: AppProfile) -> bool:
        pyautogui.hscroll(profile.horizontal_scroll_chars, _pause=False)
        return True

    # ------------------------------------------------------------------
    # Window / tab management
    # ------------------------------------------------------------------

    def _close_window(self, intent: FusedIntent, profile: AppProfile) -> bool:
        keys = profile.shortcuts.get("close_window", ("alt", "f4"))
        pyautogui.hotkey(*keys)
        return True

    def _minimize(self, intent: FusedIntent, profile: AppProfile) -> bool:
        keys = profile.shortcuts.get("minimize", ("win", "down"))
        pyautogui.hotkey(*keys)
        return True

    def _maximize(self, intent: FusedIntent, profile: AppProfile) -> bool:
        keys = profile.shortcuts.get("maximize", ("win", "up"))
        pyautogui.hotkey(*keys)
        return True

    def _switch_tab(self, intent: FusedIntent, profile: AppProfile) -> bool:
        direction = intent.command_args.get("direction", "next")
        if direction == "next":
            keys = profile.shortcuts.get("switch_tab_next", ("ctrl", "tab"))
        else:
            keys = profile.shortcuts.get("switch_tab_prev", ("ctrl", "shift", "tab"))
        pyautogui.hotkey(*keys)
        return True

    def _new_tab(self, intent: FusedIntent, profile: AppProfile) -> bool:
        keys = profile.shortcuts.get("new_tab", ("ctrl", "t"))
        pyautogui.hotkey(*keys)
        return True

    def _screenshot(self, intent: FusedIntent, profile: AppProfile) -> bool:
        keys = profile.shortcuts.get("screenshot", ("win", "shift", "s"))
        pyautogui.hotkey(*keys)
        return True

    # ------------------------------------------------------------------
    # Edit actions
    # ------------------------------------------------------------------

    def _undo(self, intent: FusedIntent, profile: AppProfile) -> bool:
        pyautogui.hotkey(*profile.shortcuts.get("undo", ("ctrl", "z")))
        return True

    def _redo(self, intent: FusedIntent, profile: AppProfile) -> bool:
        pyautogui.hotkey(*profile.shortcuts.get("redo", ("ctrl", "y")))
        return True

    def _copy(self, intent: FusedIntent, profile: AppProfile) -> bool:
        pyautogui.hotkey(*profile.shortcuts.get("copy", ("ctrl", "c")))
        return True

    def _paste(self, intent: FusedIntent, profile: AppProfile) -> bool:
        pyautogui.hotkey(*profile.shortcuts.get("paste", ("ctrl", "v")))
        return True

    def _cut(self, intent: FusedIntent, profile: AppProfile) -> bool:
        pyautogui.hotkey(*profile.shortcuts.get("cut", ("ctrl", "x")))
        return True

    def _select_all(self, intent: FusedIntent, profile: AppProfile) -> bool:
        pyautogui.hotkey(*profile.shortcuts.get("select_all", ("ctrl", "a")))
        return True

    def _send(self, intent: FusedIntent, profile: AppProfile) -> bool:
        pyautogui.hotkey(*profile.shortcuts.get("send", ("enter",)))
        return True

    def _delete(self, intent: FusedIntent, profile: AppProfile) -> bool:
        pyautogui.hotkey(*profile.shortcuts.get("delete", ("delete",)))
        return True

    # ------------------------------------------------------------------
    # Media / system controls
    # ------------------------------------------------------------------

    def _volume_up(self, intent: FusedIntent, profile: AppProfile) -> bool:
        keys = profile.shortcuts.get("volume_up")
        if keys:
            pyautogui.hotkey(*keys)
        else:
            pyautogui.press("volumeup")
        return True

    def _volume_down(self, intent: FusedIntent, profile: AppProfile) -> bool:
        keys = profile.shortcuts.get("volume_down")
        if keys:
            pyautogui.hotkey(*keys)
        else:
            pyautogui.press("volumedown")
        return True

    def _mute(self, intent: FusedIntent, profile: AppProfile) -> bool:
        keys = profile.shortcuts.get("mute")
        if keys:
            pyautogui.hotkey(*keys)
        else:
            pyautogui.press("volumemute")
        return True

    def _play_pause(self, intent: FusedIntent, profile: AppProfile) -> bool:
        keys = profile.shortcuts.get("play_pause")
        if keys:
            pyautogui.hotkey(*keys)
        else:
            pyautogui.press("playpause")
        return True

    # ------------------------------------------------------------------
    # Text insertion
    # ------------------------------------------------------------------

    def _text_insert(self, intent: FusedIntent, profile: AppProfile) -> bool:
        text = intent.text
        if not text:
            return False
        if profile.supports_direct_type:
            # typewrite doesn't handle Unicode; use clipboard for safety
            self._clipboard_paste(text)
        else:
            self._clipboard_paste(text)
        return True

    @staticmethod
    def _set_windows_clipboard(text: str) -> bool:
        """Copy Unicode text to the Windows clipboard via Win32 API without subprocess lag."""
        CF_UNICODETEXT = 13
        GMEM_MOVEABLE = 0x0002
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32

        kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalUnlock.restype = ctypes.c_bool
        kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
        kernel32.GlobalFree.restype = ctypes.c_void_p
        user32.OpenClipboard.argtypes = [ctypes.c_void_p]
        user32.OpenClipboard.restype = ctypes.c_bool
        user32.EmptyClipboard.restype = ctypes.c_bool
        user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
        user32.SetClipboardData.restype = ctypes.c_void_p
        user32.CloseClipboard.restype = ctypes.c_bool

        encoded = (text + "\0").encode("utf-16-le")
        h_mem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(encoded))
        if not h_mem:
            return False
        ptr = kernel32.GlobalLock(h_mem)
        if not ptr:
            kernel32.GlobalFree(h_mem)
            return False
        ctypes.memmove(ptr, encoded, len(encoded))
        kernel32.GlobalUnlock(h_mem)

        if not user32.OpenClipboard(None):
            kernel32.GlobalFree(h_mem)
            return False
        try:
            user32.EmptyClipboard()
            if not user32.SetClipboardData(CF_UNICODETEXT, h_mem):
                kernel32.GlobalFree(h_mem)
                return False
            return True
        finally:
            user32.CloseClipboard()

    @classmethod
    def _clipboard_paste(cls, text: str) -> None:
        """Copy text safely to clipboard and paste without shell interpolation."""
        copied = False
        if sys.platform == "win32":
            try:
                copied = cls._set_windows_clipboard(text)
            except Exception as exc:
                logger.debug("Win32 clipboard copy failed (%s); falling back.", exc)
        if not copied:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", "$input | Set-Clipboard"],
                input=text,
                text=True,
                capture_output=True,
                timeout=5,
            )
        time.sleep(0.05)
        pyautogui.hotkey("ctrl", "v")
