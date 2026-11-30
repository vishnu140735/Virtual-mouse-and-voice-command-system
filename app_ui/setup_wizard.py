"""First-Run Setup Wizard: permission/hardware check, model download, calibration prompt."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from scripts.first_run import (
    download_hand_landmarker_model,
    download_vosk_model,
    download_whisper_model,
    patch_model_paths,
)
from utils.health_check import HealthReport, run_health_check
from utils.logger import get_logger
from version import APP_NAME, __version__

logger = get_logger(__name__)


def get_setup_marker_path() -> Path:
    """Return path to the user-level first-run completion marker."""
    appdata = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    return appdata / APP_NAME / "setup_complete.json"


def is_first_run() -> bool:
    """Return True if the first-run setup wizard has not completed yet."""
    return not get_setup_marker_path().exists()


def mark_setup_complete(calibration_done: bool = False) -> Path:
    """Persist setup completion metadata so the wizard is skipped on future runs."""
    marker = get_setup_marker_path()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps(
            {
                "version": __version__,
                "calibration_done": calibration_done,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Setup completion marker saved to %s", marker)
    return marker


@dataclass
class WizardResult:
    """Outcome of running the first-run setup wizard."""

    completed: bool
    camera_ok: bool
    mic_ok: bool
    models_downloaded: bool
    calibration_done: bool


def _download_missing_models(report: HealthReport, force: bool = False) -> bool:
    """Download any missing AI models into %APPDATA%\\VirtualMouse\\models."""
    downloaded_any = False
    if not report.hand_landmarker_model.available or force:
        download_hand_landmarker_model(force=force)
        downloaded_any = True
    if not report.vosk_model.available or force:
        download_vosk_model(force=force)
        downloaded_any = True
    if not report.whisper_model.available or force:
        download_whisper_model(force=force)
        downloaded_any = True
    patch_model_paths()
    return downloaded_any


def run_setup_wizard(
    config: Dict[str, Any],
    headless: bool = False,
    force_download: bool = False,
) -> WizardResult:
    """Run the first-run setup wizard (GUI via tkinter, or headless fallback)."""
    report = run_health_check(config)

    if headless:
        logger.info("Running first-run setup wizard in headless mode.")
        downloaded = _download_missing_models(report, force=force_download)
        mark_setup_complete(calibration_done=False)
        return WizardResult(
            completed=True,
            camera_ok=report.camera.available,
            mic_ok=report.microphone.available,
            models_downloaded=downloaded,
            calibration_done=False,
        )

    try:
        import tkinter as tk
        from tkinter import messagebox, ttk
    except Exception as exc:
        logger.warning("Tkinter unavailable (%s); falling back to headless setup.", exc)
        return run_setup_wizard(config, headless=True, force_download=force_download)

    result = WizardResult(
        completed=False,
        camera_ok=report.camera.available,
        mic_ok=report.microphone.available,
        models_downloaded=False,
        calibration_done=False,
    )

    root = tk.Tk()
    root.title(f"{APP_NAME} v{__version__} — First-Run Setup")
    root.geometry("500x380")
    root.resizable(False, False)

    status_var = tk.StringVar(
        value=(
            f"Hardware & Permission Check:\n"
            f"  • Webcam: {'Ready' if report.camera.available else 'Not detected / Permission needed'}\n"
            f"  • Microphone: {'Ready' if report.microphone.available else 'Not detected / Optional'}\n\n"
            f"Models Status:\n"
            f"  • Hand Landmarker: {'Ready' if report.hand_landmarker_model.available else 'Needs download (~8 MB)'}\n"
            f"  • Vosk Speech: {'Ready' if report.vosk_model.available else 'Needs download (~40 MB)'}\n"
            f"  • Whisper Dictation: {'Ready' if report.whisper_model.available else 'Needs download (~40 MB)'}"
        )
    )
    calibrate_var = tk.BooleanVar(value=True)

    frame = ttk.Frame(root, padding=20)
    frame.pack(fill=tk.BOTH, expand=True)

    ttk.Label(
        frame,
        text=f"Welcome to {APP_NAME} (v{__version__})",
        font=("Segoe UI", 13, "bold"),
    ).pack(anchor="w", pady=(0, 10))

    ttk.Label(frame, textvariable=status_var, justify="left").pack(anchor="w", pady=(0, 15))

    ttk.Checkbutton(
        frame,
        text="Show quick gesture calibration tip after setup (Open Palm = Activate, Fist = Pause)",
        variable=calibrate_var,
    ).pack(anchor="w", pady=(0, 20))

    btn_frame = ttk.Frame(frame)
    btn_frame.pack(fill=tk.X, side=tk.BOTTOM)

    def _on_install_and_continue() -> None:
        status_var.set("Downloading any missing AI models... Please wait.")
        root.update_idletasks()
        result.models_downloaded = _download_missing_models(report, force=force_download)
        if calibrate_var.get():
            messagebox.showinfo(
                "Gesture Quick Calibration",
                "Tip: Hold an Open Palm for 0.5s in front of your webcam to activate cursor tracking, "
                "and hold a Fist for 0.5s to pause anytime.",
            )
            result.calibration_done = True
        mark_setup_complete(calibration_done=result.calibration_done)
        result.completed = True
        root.destroy()

    def _on_skip() -> None:
        mark_setup_complete(calibration_done=False)
        result.completed = True
        root.destroy()

    ttk.Button(btn_frame, text="Check & Download Models", command=_on_install_and_continue).pack(
        side=tk.RIGHT, padx=(8, 0)
    )
    ttk.Button(btn_frame, text="Skip for Now", command=_on_skip).pack(side=tk.RIGHT)

    root.mainloop()
    return result
