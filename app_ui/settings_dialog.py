"""Interactive Settings Dialog, Live Pinch Calibration, and Gesture Cheat Sheet."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from utils.config import load_config, save_config
from utils.logger import get_logger
from version import APP_NAME, __version__

logger = get_logger(__name__)


def enumerate_cameras(max_probe: int = 4) -> List[int]:
    """Return a list of accessible webcam indices (defaults to [0] if none found)."""
    found: List[int] = []
    try:
        import cv2

        for idx in range(max_probe):
            cap = cv2.VideoCapture(idx)
            if cap is not None and cap.isOpened():
                found.append(idx)
                cap.release()
    except Exception as exc:
        logger.debug("Camera enumeration error: %s", exc)
    return found or [0]


def enumerate_microphones() -> List[Tuple[Optional[int], str]]:
    """Return available audio input devices as (device_index_or_None, label)."""
    devices: List[Tuple[Optional[int], str]] = [(None, "System Default")]
    try:
        import sounddevice as sd

        for idx, dev in enumerate(sd.query_devices()):
            if dev.get("max_input_channels", 0) > 0:
                devices.append((idx, f"[{idx}] {dev.get('name', f'Mic {idx}')}"))
    except Exception as exc:
        logger.debug("Microphone enumeration error: %s", exc)
    return devices


def compute_calibrated_pinch_ratio(
    pinch_ratios: List[float],
    rest_ratios: Optional[List[float]] = None,
) -> float:
    """Compute personalized pinch threshold clamped safely to [0.18, 0.65]."""
    if not pinch_ratios:
        return 0.35
    avg_pinch = sum(pinch_ratios) / len(pinch_ratios)
    if rest_ratios:
        avg_rest = sum(rest_ratios) / len(rest_ratios)
        thresh = 0.5 * (avg_pinch + avg_rest)
    else:
        thresh = avg_pinch * 1.45
    return round(max(0.18, min(0.65, thresh)), 3)


def compute_calibrated_mic_settings(
    noise_rms_samples: List[float],
    speech_rms_samples: Optional[List[float]] = None,
) -> Tuple[float, float]:
    """Compute calibrated (mic_gain, speech_prob_threshold) safely clamped."""
    avg_noise = (
        sum(noise_rms_samples) / len(noise_rms_samples) if noise_rms_samples else 0.002
    )
    if speech_rms_samples:
        avg_speech = sum(speech_rms_samples) / len(speech_rms_samples)
        # Aim for ~0.08 target RMS during normal speech
        gain = max(1.0, min(12.0, 0.08 / max(avg_speech, 1e-4)))
        snr = avg_speech / max(avg_noise, 1e-5)
        prob_thresh = 0.40 if snr >= 4.0 else (0.52 if snr >= 2.0 else 0.60)
    else:
        if avg_noise < 0.0005:
            gain, prob_thresh = 3.0, 0.42
        elif avg_noise > 0.015:
            gain, prob_thresh = 1.0, 0.58
        else:
            gain, prob_thresh = 1.5, 0.45
    return round(gain, 2), round(prob_thresh, 2)


def calibrate_mic_from_stream(
    device: Optional[int] = None,
    sample_rate: int = 16000,
    duration_sec: float = 2.5,
) -> Optional[Tuple[float, float]]:
    """Sample live microphone audio to calibrate mic_gain and Silero VAD threshold."""
    try:
        import numpy as np
        import sounddevice as sd
    except Exception as exc:
        logger.warning("Microphone calibration dependencies unavailable: %s", exc)
        return None

    total_frames = max(1600, int(sample_rate * duration_sec))
    try:
        recorded = sd.rec(
            total_frames,
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=device,
        )
        sd.wait()
    except Exception as exc:
        logger.warning("Microphone calibration capture failed: %s", exc)
        return None

    samples = recorded[:, 0] if recorded.ndim > 1 else recorded
    block = int(sample_rate * 0.02)
    rms_values = [
        float(np.sqrt(np.mean(samples[i : i + block] ** 2)))
        for i in range(0, len(samples) - block + 1, block)
    ]
    if not rms_values:
        return None

    sorted_rms = sorted(rms_values)
    n = len(sorted_rms)
    noise_slice = sorted_rms[: max(1, n // 2)]
    avg_noise = sum(noise_slice) / len(noise_slice)
    speech_slice = [r for r in sorted_rms[max(1, (n * 7) // 10) :] if r > max(avg_noise * 2.2, 0.001)]
    return compute_calibrated_mic_settings(noise_slice, speech_slice or None)


def calibrate_pinch_from_webcam(
    camera_index: int = 0,
    num_samples: int = 12,
    timeout_sec: float = 5.0,
) -> Optional[float]:
    """Sample live hand frames from webcam to calibrate personalized pinch ratio."""
    try:
        from vision.capture import VideoCaptureModule
        from vision.gesture_classifier import extract_features
        from vision.landmarks import HandLandmarkExtractor
    except Exception as exc:
        logger.warning("Calibration modules unavailable: %s", exc)
        return None

    cap = VideoCaptureModule(camera_index=camera_index)
    extractor = HandLandmarkExtractor()
    if not cap.start() or not extractor.is_ready:
        cap.release()
        extractor.close()
        return None

    samples: List[float] = []
    deadline = time.monotonic() + timeout_sec
    try:
        while len(samples) < num_samples and time.monotonic() < deadline:
            frame = cap.read_frame()
            if frame is None:
                continue
            lm = extractor.extract(frame.rgb)
            if lm is not None:
                feats = extract_features(lm)
                samples.append(float(feats[0]))  # thumb_index_dist / palm_size
    finally:
        extractor.close()
        cap.release()

    if len(samples) < 3:
        return None
    return compute_calibrated_pinch_ratio(samples)


def open_cheat_sheet_dialog() -> None:
    """Display a clean quick-reference cheat sheet for gestures and voice commands."""
    try:
        import tkinter as tk
        from tkinter import ttk
    except Exception as exc:
        logger.warning("Cheat sheet unavailable (tkinter missing: %s).", exc)
        return

    root = tk.Tk()
    root.title(f"{APP_NAME} v{__version__} — Gesture & Voice Cheat Sheet")
    root.geometry("540x430")
    root.resizable(False, False)

    frame = ttk.Frame(root, padding=16)
    frame.pack(fill="both", expand=True)

    ttk.Label(
        frame,
        text="Hand Gestures & Voice Commands",
        font=("Segoe UI", 12, "bold"),
    ).pack(anchor="w", pady=(0, 8))

    body = (
        "HAND GESTURES\n"
        "  • Open Palm (hold 0.5s)   → Activate tracking\n"
        "  • Fist (hold 0.5s)        → Pause tracking\n"
        "  • Index Finger            → Move cursor\n"
        "  • Thumb-Index Pinch       → Left Click (hold >0.35s to Drag)\n"
        "  • Index + Middle Together → Right Click\n"
        "  • 3 Fingers Up + Move Y   → Scroll Up / Down\n"
        "  • Thumb + Pinky + Move Y  → Volume Up / Down\n\n"
        "VOICE MODES\n"
        "  • 'command mode' / 'hey mouse' → Voice commands\n"
        "  • 'type mode' / 'start typing' → Speech dictation\n"
        "  • 'stop listening' / 'sleep'   → Idle mode\n\n"
        "POPULAR VOICE COMMANDS\n"
        "  • 'scroll up/down', 'next/previous tab', 'new tab'\n"
        "  • 'open <app>' (e.g. 'open chrome'), 'take screenshot'\n"
        "  • 'copy', 'paste', 'undo', 'volume up/down', 'mute'\n"
        "  • 'close tab', 'send it', 'delete that' (require YES / Left-Click)"
    )
    txt = tk.Text(frame, height=18, wrap="word", font=("Consolas", 9), relief="flat")
    txt.insert("1.0", body)
    txt.configure(state="disabled")
    txt.pack(fill="both", expand=True, pady=(0, 10))

    ttk.Button(frame, text="Close", command=root.destroy).pack(anchor="e")
    root.mainloop()


def open_settings_dialog(
    config_path: Optional[Path | str] = None,
    on_apply: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Optional[Dict[str, Any]]:
    """Open an interactive settings & live calibration window."""
    try:
        import tkinter as tk
        from tkinter import messagebox, ttk
    except Exception as exc:
        logger.warning("Settings dialog unavailable (tkinter missing: %s).", exc)
        return None

    cfg = load_config(config_path)
    vision_cfg = cfg["vision"]
    audio_cfg = cfg["audio"]
    display_cfg = cfg["display"]

    cameras = enumerate_cameras()
    mics = enumerate_microphones()
    mic_labels = [label for _, label in mics]

    saved_result: Dict[str, Any] = {}

    root = tk.Tk()
    root.title(f"{APP_NAME} v{__version__} — Settings & Calibration")
    root.geometry("510x580")
    root.resizable(False, False)

    frame = ttk.Frame(root, padding=16)
    frame.pack(fill="both", expand=True)

    vad_cfg = audio_cfg.get("vad", {})
    cutoff_var = tk.DoubleVar(value=float(vision_cfg.get("one_euro_min_cutoff", 1.2)))
    deadzone_var = tk.IntVar(value=int(vision_cfg.get("cursor_deadzone_px", 3)))
    pinch_var = tk.DoubleVar(value=float(vision_cfg.get("base_pinch_ratio", 0.35)))
    hold_var = tk.DoubleVar(value=float(vision_cfg.get("activate_hold_sec", 0.5)))
    cam_var = tk.IntVar(value=int(vision_cfg.get("camera_index", 0)))
    mic_gain_var = tk.DoubleVar(value=float(vad_cfg.get("mic_gain", 1.0)))
    vad_prob_var = tk.DoubleVar(value=float(vad_cfg.get("speech_prob_threshold", 0.45)))

    cur_dev = audio_cfg.get("device")
    cur_mic_label = next((lbl for idx, lbl in mics if idx == cur_dev), mic_labels[0])
    mic_var = tk.StringVar(value=cur_mic_label)

    hud_var = tk.BooleanVar(value=bool(display_cfg.get("show_hud", True)))
    sound_var = tk.BooleanVar(value=bool(display_cfg.get("audio_feedback", True)))
    euro_var = tk.BooleanVar(value=bool(vision_cfg.get("adaptive_1euro", True)))
    stab_var = tk.BooleanVar(value=bool(vision_cfg.get("pinch_stabilize", True)))

    def _add_slider(label: str, var, frm: float, to: float, res: float, row: int) -> None:
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=4)
        scale = tk.Scale(
            frame,
            variable=var,
            from_=frm,
            to=to,
            resolution=res,
            orient="horizontal",
            length=230,
        )
        scale.grid(row=row, column=1, sticky="e", pady=2)

    _add_slider("Cursor Smoothness (1-Euro Cutoff)", cutoff_var, 0.3, 3.0, 0.1, 0)
    _add_slider("Cursor Deadzone (px)", deadzone_var, 0, 12, 1, 1)
    _add_slider("Pinch Sensitivity Ratio", pinch_var, 0.20, 0.55, 0.01, 2)
    _add_slider("Activation Hold Time (sec)", hold_var, 0.2, 1.5, 0.1, 3)
    _add_slider("Mic Input Gain (x)", mic_gain_var, 1.0, 12.0, 0.2, 4)
    _add_slider("VAD Speech Threshold", vad_prob_var, 0.20, 0.85, 0.05, 5)

    ttk.Label(frame, text="Webcam Index").grid(row=6, column=0, sticky="w", pady=6)
    ttk.Combobox(frame, textvariable=cam_var, values=cameras, state="readonly", width=28).grid(
        row=6, column=1, sticky="e"
    )

    ttk.Label(frame, text="Microphone").grid(row=7, column=0, sticky="w", pady=6)
    mic_combo = ttk.Combobox(frame, textvariable=mic_var, values=mic_labels, state="readonly", width=28)
    mic_combo.grid(row=7, column=1, sticky="e")

    ttk.Label(frame, text="Live Mic VU Level").grid(row=8, column=0, sticky="w", pady=4)
    vu_bar = ttk.Progressbar(frame, length=230, mode="determinate", maximum=100)
    vu_bar.grid(row=8, column=1, sticky="e", pady=4)

    ttk.Checkbutton(frame, text="Show Floating Status HUD", variable=hud_var).grid(
        row=9, column=0, columnspan=2, sticky="w", pady=3
    )
    ttk.Checkbutton(frame, text="Enable Audio Chimes", variable=sound_var).grid(
        row=10, column=0, columnspan=2, sticky="w", pady=3
    )
    ttk.Checkbutton(frame, text="Adaptive 1-Euro Smoothing", variable=euro_var).grid(
        row=11, column=0, columnspan=2, sticky="w", pady=3
    )
    ttk.Checkbutton(frame, text="Pinch Click Stabilization", variable=stab_var).grid(
        row=12, column=0, columnspan=2, sticky="w", pady=3
    )

    vu_state = {"stream": None, "level": 0.0, "closed": False}

    def _stop_vu_stream() -> None:
        st = vu_state.get("stream")
        vu_state["stream"] = None
        if st is not None:
            try:
                st.stop()
                st.close()
            except Exception:
                pass

    def _start_vu_stream() -> None:
        _stop_vu_stream()
        try:
            import numpy as np
            import sounddevice as sd

            sel_dev = next((idx for idx, lbl in mics if lbl == mic_var.get()), None)

            def _cb(indata, frames, time_info, status):
                gain = float(mic_gain_var.get())
                rms = float(np.sqrt(np.mean((indata[:, 0] * gain) ** 2)))
                vu_state["level"] = 0.6 * vu_state["level"] + 0.4 * min(1.0, rms * 12.0)

            stream = sd.InputStream(
                samplerate=int(audio_cfg.get("sample_rate", 16000)),
                channels=1,
                dtype="float32",
                blocksize=320,
                device=sel_dev,
                callback=_cb,
            )
            stream.start()
            vu_state["stream"] = stream
        except Exception as exc:
            logger.debug("Live VU meter unavailable: %s", exc)

    mic_combo.bind("<<ComboboxSelected>>", lambda _e: _start_vu_stream())
    _start_vu_stream()

    def _update_vu() -> None:
        if vu_state["closed"]:
            return
        vu_bar["value"] = int(min(100, vu_state["level"] * 100))
        root.after(60, _update_vu)

    root.after(60, _update_vu)

    def _on_calibrate() -> None:
        messagebox.showinfo(
            "Pinch Calibration",
            "Hold a comfortable Thumb-Index Pinch in front of your webcam for 3 seconds after clicking OK.",
        )
        calibrated = calibrate_pinch_from_webcam(camera_index=int(cam_var.get()), timeout_sec=3.5)
        if calibrated is not None:
            pinch_var.set(calibrated)
            messagebox.showinfo("Calibration Complete", f"Updated Pinch Ratio to {calibrated:.3f}.")
        else:
            messagebox.showwarning(
                "Calibration Failed",
                "Could not detect a hand clearly. Please check lighting and camera.",
            )

    def _on_calibrate_mic() -> None:
        _stop_vu_stream()
        messagebox.showinfo(
            "Microphone Calibration",
            "After clicking OK, stay silent briefly then speak 'command mode' naturally for 2.5 seconds.",
        )
        sel_dev = next((idx for idx, lbl in mics if lbl == mic_var.get()), None)
        res = calibrate_mic_from_stream(
            device=sel_dev,
            sample_rate=int(audio_cfg.get("sample_rate", 16000)),
            duration_sec=2.5,
        )
        _start_vu_stream()
        if res is not None:
            gain, prob_t = res
            mic_gain_var.set(gain)
            vad_prob_var.set(prob_t)
            messagebox.showinfo(
                "Mic Calibration Complete",
                f"Calibrated Mic Gain to {gain:.2f}x and VAD Threshold to {prob_t:.2f}.",
            )
        else:
            messagebox.showwarning(
                "Mic Calibration Failed",
                "Could not capture microphone audio. Please verify your microphone device.",
            )

    def _close_dialog() -> None:
        vu_state["closed"] = True
        _stop_vu_stream()
        root.destroy()

    def _on_save() -> None:
        vision_cfg["one_euro_min_cutoff"] = round(float(cutoff_var.get()), 2)
        vision_cfg["cursor_deadzone_px"] = int(deadzone_var.get())
        vision_cfg["base_pinch_ratio"] = round(float(pinch_var.get()), 3)
        vision_cfg["activate_hold_sec"] = round(float(hold_var.get()), 2)
        vision_cfg["deactivate_hold_sec"] = round(float(hold_var.get()), 2)
        vision_cfg["camera_index"] = int(cam_var.get())
        vision_cfg["adaptive_1euro"] = bool(euro_var.get())
        vision_cfg["pinch_stabilize"] = bool(stab_var.get())

        selected_lbl = mic_var.get()
        audio_cfg["device"] = next((idx for idx, lbl in mics if lbl == selected_lbl), None)
        audio_cfg.setdefault("vad", {})["mic_gain"] = round(float(mic_gain_var.get()), 2)
        audio_cfg["vad"]["speech_prob_threshold"] = round(float(vad_prob_var.get()), 2)
        display_cfg["show_hud"] = bool(hud_var.get())
        display_cfg["audio_feedback"] = bool(sound_var.get())

        save_config(cfg, config_path)
        saved_result.update(cfg)
        if on_apply is not None:
            on_apply(cfg)
        _close_dialog()

    root.protocol("WM_DELETE_WINDOW", _close_dialog)

    btn_row = ttk.Frame(frame)
    btn_row.grid(row=13, column=0, columnspan=2, sticky="ew", pady=(14, 0))
    ttk.Button(btn_row, text="Calibrate My Pinch", command=_on_calibrate).pack(side="left")
    ttk.Button(btn_row, text="Calibrate Mic", command=_on_calibrate_mic).pack(side="left", padx=(6, 0))
    ttk.Button(btn_row, text="Save & Apply", command=_on_save).pack(side="right", padx=(6, 0))
    ttk.Button(btn_row, text="Cancel", command=_close_dialog).pack(side="right")

    root.mainloop()
    return saved_result or None
