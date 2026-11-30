# User Guide — Virtual Mouse & Voice Control

Welcome! This guide explains how to install, set up, and use the **Gesture and Voice Controlled Universal Computer Interaction System** on Windows without needing any programming background.

---

## 1. System Requirements

- **Operating System:** Windows 10 or Windows 11 (64-bit)
- **Webcam:** Any standard USB or built-in laptop webcam
- **Microphone:** Optional (required only for voice commands and dictation; the app runs in gesture-only mode if no microphone is present)
- **Internet Connection (first run only):** Required once to download the offline AI models (~90 MB total)

---

## 2. Installation

### Option A: Packaged Windows Release (Recommended for Non-Technical Users)
1. Download the latest `VirtualMouse-<version>-windows.zip` from the project's **GitHub Releases** page.
2. Right-click the `.zip` file → **Extract All…** to a folder of your choice (e.g., `C:\Apps\VirtualMouse`).
3. Double-click **`VirtualMouse.exe`**.
   - The app runs quietly in your **Windows System Tray** (bottom-right taskbar near the clock) with a green/amber circle icon—no terminal window is needed.

### Option B: Running from Source (Python 3.10+)
1. Open PowerShell in the project folder and create a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Launch the app:
   ```powershell
   python main.py          # White Minimalist Bento Dashboard (default)
   python main.py --tray   # Background Windows System Tray + Floating Status Pill
   ```

---

## 3. First-Run Setup

When you run `VirtualMouse.exe` for the first time (or run `python main.py --wizard` / `python scripts/first_run.py`):

1. **Hardware & Permission Check:** The setup wizard checks whether Windows grants access to your webcam and microphone.
2. **Offline Model Download:** Click **Check & Download Models** to automatically download the required local AI models into `%APPDATA%\VirtualMouse\models\`:
   - `hand_landmarker.task` (~8 MB — MediaPipe hand tracking)
   - `vosk-model-small-en-us-0.15` (~40 MB — offline voice command recognition)
   - `faster-whisper-tiny` (~40 MB — offline speech dictation)
3. **Quick Calibration Tip:** Hold an **Open Palm** for ~0.5 seconds to activate cursor tracking, and hold a **Fist** for ~0.5 seconds to pause anytime.

After setup finishes, your preferences are saved so future launches start immediately. You can re-run the wizard anytime from the System Tray menu (**Run Setup Wizard**).

---

## 4. Desktop Bento UI, Floating Pill & System Tray Controls

### Minimalist White Bento Dashboard (`python main.py`)
- **Live Hand Tracking (2×2 Hero Card):** Displays your webcam feed, 21 hand landmarks, and a `0% → 100%` hold-progress ring when toggling tracking on/off.
- **Live Status Card:** Shows `ACTIVE` / `PAUSED` state, detected gesture, hold progress bar, and one-click `Idle` / `Command` / `Dictation` voice mode buttons.
- **Context & Safety Gate Card:** Shows the active Windows app profile (e.g., `Browser`, `VS Code`) and `Confirm` / `Cancel` buttons whenever a destructive action is pending.
- **Recent Activity & Quick Actions:** Live log of executed actions plus **Settings & Calibration...** and **Gesture & Voice Cheat Sheet**.

### Windows System Tray & Floating Status Pill (`python main.py --tray` or `VirtualMouse.exe`)
- **Floating Status Pill:** A translucent white, click-through overlay pinned to the top-right corner showing live `Gesture` and `Voice` states plus a 4-second countdown banner when confirmation is required (disable with `--no-hud`).
- **Audio Chimes:** Subtle non-blocking Windows tones play on activation/pause, voice mode switches, and confirmation prompts (disable with `--no-sound`).
- **Tray Menu:** Right-click the green/amber circle icon in the System Tray for **Start/Stop Tracking**, **Settings & Calibration...**, **Gesture & Voice Cheat Sheet**, **Run Setup Wizard**, **Start on Windows Login** (opt-in), **Check for Updates**, **Open Logs Folder**, and **Quit**.

---

## 5. Full Hand Gesture List

To prevent accidental cursor jumps when you move your hands naturally, cursor tracking starts **INACTIVE** until you activate it.

| Gesture | Hold / Action | What It Does |
|---|---|---|
| **Open Palm** (all 5 fingers extended) | Hold ~0.5 s | **Activate** gesture cursor control |
| **Fist** (all fingers folded) | Hold ~0.5 s | **Deactivate** (pause) gesture cursor control |
| **Index Finger Up** (only index extended) | Move hand | **Move cursor** smoothly across the screen |
| **Thumb–Index Pinch** (brief) | Pinch & release | **Left click** |
| **Thumb–Index Pinch** (held > 0.35 s) | Pinch & hold + move | **Drag and drop** (release pinch to drop) |
| **Two Fingers Up** (index + middle extended together) | Pose | **Right click** |
| **Three Fingers Up** (index + middle + ring extended) | Move up / down | **Scroll up / down** |
| **Thumb + Pinky** ("Shaka", other fingers folded) | Move up / down | **Volume up / down** |

> **Emergency Stop:** Moving your cursor quickly to the extreme corner of the screen triggers PyAutoGUI's built-in failsafe, or hold a **Fist** for 0.5 seconds to pause tracking.

---

## 6. Full Voice Command & Dictation List

The voice engine has three modes:
- **IDLE** (default): listens only for mode-switch phrases.
- **COMMAND**: recognizes short control commands offline via Vosk (auto-returns to IDLE after 8 seconds of silence).
- **DICTATION**: transcribes full sentences via faster-whisper and pastes them into the active text box (auto-returns to IDLE after 20 seconds of silence).

### Mode-Switching Phrases
| Say This | Switches To |
|---|---|
| `"command mode"`, `"command"`, or `"hey mouse"` | **COMMAND** mode |
| `"type mode"`, `"dictation mode"`, `"start typing"`, or `"type"` | **DICTATION** mode |
| `"stop listening"`, `"sleep"`, `"pause mouse"`, or `"idle"` | **IDLE** mode |

### Spoken Control Commands (in COMMAND Mode)
| Category | Say This | Action |
|---|---|---|
| **Scrolling** | `"scroll up"` / `"go up"` | Scroll up |
| | `"scroll down"` / `"go down"` | Scroll down |
| | `"scroll left"` / `"scroll right"` | Horizontal scroll |
| **Windows & Tabs** | `"open <app>"` / `"launch <app>"` | Focus or launch an app (e.g. `"open chrome"`, `"open notepad"`) |
| | `"close window"` / `"close"` | Close active window *(requires confirmation)* |
| | `"close tab"` | Close current tab *(requires confirmation)* |
| | `"minimize"` / `"maximize"` | Minimize or maximize active window |
| | `"new tab"` | Open a new tab (`Ctrl+T`) |
| | `"next tab"` / `"previous tab"` | Switch browser/editor tabs |
| | `"screenshot"` / `"take screenshot"` | Open Windows Snipping Tool (`Win+Shift+S`) |
| **Editing & Actions** | `"undo"` / `"redo"` | Undo (`Ctrl+Z`) or Redo (`Ctrl+Y` / `Ctrl+Shift+Z`) |
| | `"copy"` / `"paste"` / `"cut"` | Clipboard Copy / Paste / Cut |
| | `"select all"` | Select all (`Ctrl+A`) |
| | `"send"` / `"send it"` | Send/Submit (`Enter`) *(requires confirmation)* |
| | `"delete"` / `"delete that"` | Delete (`Delete`) *(requires confirmation)* |
| **Media & Audio** | `"volume up"` / `"volume down"` | Increase or decrease volume |
| | `"mute"` | Toggle mute |
| | `"play"` / `"pause"` / `"play pause"` | Play or pause media |

### Safety Confirmation Gate
Destructive actions (such as `"close window"` or `"close tab"`) **do not execute immediately**. The system enters a 4-second confirmation window:
- **To confirm:** Say `"yes"`, `"confirm"`, `"do it"`, `"proceed"`, `"ok"`, `"yeah"`, or `"yep"` — OR perform a **Left Click** gesture.
- **To cancel:** Say `"no"`, `"cancel"`, `"stop"`, `"abort"`, `"nope"`, or `"never mind"` — OR wait 4 seconds for automatic cancellation.

---

## 7. How Adaptive Personalization & Tuning Work

Every user has a different hand size, camera distance, and room lighting. Instead of rigid fixed pixel rules, the gesture classifier adapts automatically in real time:
1. **Scale-Invariant Geometry:** All finger distances are normalized by your **palm size** (wrist-to-middle-knuckle distance), so gestures work whether your hand is close to or further from the camera.
2. **Adaptive Thresholds:** Pinch and two-finger thresholds recalibrate dynamically based on:
   - Apparent palm size / hand-to-camera distance
   - Ambient frame brightness (slightly relaxed thresholds in dim rooms for >93% low-light stability)
   - Hand movement speed (tighter click thresholds during fast cursor movement to prevent accidental clicks)
3. **Interactive Calibration & Settings (No Code Needed):**
   - Click **Settings & Calibration...** in the Bento UI or System Tray menu to adjust **1-Euro Cursor Smoothness**, **Deadzone**, **Pinch Sensitivity**, **Hold Time**, **Webcam**, **Microphone**, **Floating HUD**, and **Audio Chimes**.
   - Click **Calibrate My Pinch** to sample your own thumb–index pinch from the webcam and automatically save a personalized `base_pinch_ratio` to [config.yaml](config.yaml).
   - **1-Euro Filtering & Pinch Stabilization:** Keeps the pointer steady on small buttons while tracking fast hand sweeps with minimal lag, and locks cursor coordinates on pinch-down so clicks don't drift.

---

## 8. Troubleshooting

### Camera Not Detected
- Make sure no other app (Zoom, Teams, Camera app) is locking the webcam.
- Check **Windows Settings → Privacy & security → Camera** and ensure desktop apps are allowed to access the camera.
- If you have multiple webcams, change `vision.camera_index` in `config.yaml` from `0` to `1` (or run `python main.py --camera 1`).
- Check `logs/virtual_mouse.log` for `HealthCheck` lines to see the exact reason.

### Microphone Not Working / Voice Commands Ignored
- Check **Windows Settings → Privacy & security → Microphone** and verify your default input device in **Sound Settings**.
- Make sure you switched out of IDLE mode first by saying `"command mode"` (or `"type mode"` for dictation).
- Verify that `%APPDATA%\VirtualMouse\models\vosk-model-small-en-us-0.15` exists; if not, run **Run Setup Wizard** from the tray menu or `python scripts/first_run.py`.
- Note: If no microphone is detected, the app automatically degrades to **gesture-only mode** instead of crashing.

### Gestures Not Recognized or Erratic Cursor
- **Activate first:** Hold an **Open Palm** for 0.5 seconds until the HUD/status shows `ACTIVE`.
- Improve front lighting (avoid a bright window directly behind you) and keep your whole hand inside the camera frame.
- Adjust `vision.frame_margin` in `config.yaml` (`0.15` by default) if you have trouble reaching screen corners.
- Increase `vision.cursor_smoothing` or `vision.cursor_deadzone_px` if the pointer feels jittery.
