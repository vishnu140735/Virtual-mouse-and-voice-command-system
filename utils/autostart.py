"""Opt-in Windows auto-start management via HKCU Run registry key (off by default)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional

from utils.logger import get_logger
from version import APP_NAME

logger = get_logger(__name__)

_RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"


def get_default_launch_command() -> str:
    """Build the command string registered for Windows login auto-start."""
    if getattr(sys, "frozen", False):
        return f'"{sys.executable}" --tray'
    main_script = Path(__file__).resolve().parent.parent / "main.py"
    return f'"{sys.executable}" "{main_script}" --tray'


def is_autostart_enabled(app_name: str = APP_NAME) -> bool:
    """Return True if the Windows HKCU Run entry exists."""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY_PATH, 0, winreg.KEY_READ) as key:
            winreg.QueryValueEx(key, app_name)
            return True
    except FileNotFoundError:
        return False
    except Exception as exc:
        logger.debug("Auto-start registry check unavailable: %s", exc)
        return False


def set_autostart(
    enabled: bool,
    command: Optional[str] = None,
    app_name: str = APP_NAME,
) -> bool:
    """Enable or disable opt-in Windows login auto-start. Returns True on success."""
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, _RUN_KEY_PATH, 0, winreg.KEY_SET_VALUE
        ) as key:
            if enabled:
                cmd = command or get_default_launch_command()
                winreg.SetValueEx(key, app_name, 0, winreg.REG_SZ, cmd)
                logger.info("Enabled Windows login auto-start (%s).", cmd)
            else:
                try:
                    winreg.DeleteValue(key, app_name)
                    logger.info("Disabled Windows login auto-start.")
                except FileNotFoundError:
                    pass
        return True
    except Exception as exc:
        logger.warning("Failed to update Windows auto-start setting: %s", exc)
        return False
