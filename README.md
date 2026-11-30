# Virtual Mouse & Voice Control

A hands-free Windows desktop interaction system combining **real-time hand gesture tracking** (OpenCV + MediaPipe + adaptive thresholding) with **offline voice commands and dictation** (sounddevice + Vosk + faster-whisper), unified through a **command fusion layer**, **application-aware profiles**, and a **safety confirmation gate**.

## Features

- **Hands-Free Cursor & Clicks:** Move cursor, left-click, right-click, and drag-and-drop using a standard webcam with open-palm/fist activation gating and jitter-reduction smoothing.
- **Adaptive Thresholding:** Automatically adjusts gesture sensitivity to hand size/distance, ambient room lighting, and hand movement speed.
- **Offline Voice Control & Dictation:** Switch between `IDLE`, `COMMAND` (Vosk low-latency grammar), and `DICTATION` (faster-whisper transcription) modes completely offline.
- **Safety Confirmation Gate:** Destructive actions (`close_window`, `close tab`) require explicit voice (`"yes"` / `"confirm"`) or left-click confirmation.
- **Windows App Profiles:** Automatically adapts scroll speed and hotkeys for Browser, VS Code, Text Editor, Media Player, and File Explorer.
- **Resilient & Packaged:** Startup health checks, graceful fallback (gesture-only if mic is unavailable, audio-only if camera disconnects), rotating logs, first-run model setup wizard, white minimalist Bento UI, floating status HUD, audio chimes, and Windows system tray controls.

---

## Quickstart

### Option 1: Run from Source (Windows, Python 3.10+)

1. **Create and activate the virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Download offline AI models (first run, ~90 MB total):**
   ```powershell
   python scripts\first_run.py
   ```

3. **Run the application:**
   ```powershell
   python main.py               # Standard mode with webcam preview window
   python main.py --tray        # Background Windows system tray mode
   python main.py --no-audio    # Gesture-only mode (no microphone)
   python main.py --dry-run     # Safe test mode (logs actions without moving mouse)
   ```

4. **Run automated tests:**
   ```powershell
   python -m pytest tests\ -v
   ```

### Option 2: Build Windows Executable (`VirtualMouse.exe`)

```powershell
python scripts\build.py
# Output: dist\VirtualMouse\VirtualMouse.exe
```

---

## Documentation

- **[User Guide](USER_GUIDE.md)** — Installation, first-run wizard, full gesture & voice command reference, personalization/tuning in `config.yaml`, and troubleshooting.
- **[Developer Guide](DEVELOPER_GUIDE.md)** — Architecture overview (M1–M15), folder structure, how to add new gestures, voice commands, and app profiles, and running tests/builds.
- **[Changelog](CHANGELOG.md)** — Release notes and version history (`v0.1.0`).
