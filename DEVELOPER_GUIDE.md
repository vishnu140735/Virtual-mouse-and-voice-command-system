# Developer Guide — Virtual Mouse & Voice Control

This guide is for developers extending, maintaining, or testing the codebase.

---

## 1. Architecture Overview (Modules M1–M15)

The system runs a multi-threaded pipeline where **Vision** and **Audio** produce independent events that merge in a thread-safe **Command Fusion Layer**, pass through an **Application Profile & Confirmation Gate**, and execute via **PyAutoGUI**.

```text
  Webcam ──► [M1 VideoCapture] ──► [M2 HandLandmarks] ──► [M3 GestureClassifier] ──► [M4 ActivationControl]
                                                                                              │
                                                                                              ▼
  Mic ─────► [M5 AudioCapture+VAD] ──► [M6 ModeController] ──┬──► [M7 VoskIntentParser] ──► [M9 FusionEngine]
                                                             └──► [M8 DictationEngine]  ─────────┘
                                                                                              │
                                                                                              ▼
  [M15 EvaluationHarness] ◄── [M13-M14 ThreadCoordinator] ──► [M12 ConfirmationGate] ──► [M11 OSActionExecutor]
                                                                       ▲                          │
                                                                       └── [M10 AppProfileRegistry]
```

### Module Breakdown (M1–M15)

| ID | Module | File | Responsibility |
|---|---|---|---|
| **M1** | Video Capture | [`vision/capture.py`](vision/capture.py) | OpenCV capture, resize, mirror flip, RGB/grayscale brightness, reconnect |
| **M2** | Hand Landmarks | [`vision/landmarks.py`](vision/landmarks.py) | 21-point landmark extraction (MediaPipe `HandLandmarker` Tasks API + legacy fallback) |
| **M3** | Gesture Classifier | [`vision/gesture_classifier.py`](vision/gesture_classifier.py) | Scale-invariant feature extraction, adaptive thresholds, optional `sklearn` classifier, confidence gating |
| **M4** | Activation Control | [`vision/activation_control.py`](vision/activation_control.py) | Open-palm/fist active state gating, click cooldown, EMA cursor smoothing & deadzone |
| **M5** | Audio Capture & VAD | [`audio/capture_vad.py`](audio/capture_vad.py) | `sounddevice` 16 kHz stream + `AdaptiveEnergyVAD` noise-floor tracking |
| **M6** | Mode Controller | [`audio/mode_controller.py`](audio/mode_controller.py) | `IDLE` / `COMMAND` / `DICTATION` state machine with voice triggers and timeouts |
| **M7** | Intent Parser | [`audio/intent_parser.py`](audio/intent_parser.py) | Offline Vosk ASR + longest-first phrase grammar (`CommandIntent`) |
| **M8** | Dictation Engine | [`audio/dictation.py`](audio/dictation.py) | Async `faster-whisper` Tiny worker thread (`DictationResult`) |
| **M9** | Command Fusion | [`fusion/engine.py`](fusion/engine.py) | Merges vision & audio into `FusedIntent`; suppresses gesture clicks for 200 ms after voice commands |
| **M10** | App Profiles | [`app_control/app_profiles.py`](app_control/app_profiles.py) | Foreground executable lookup (`pywinauto` + `psutil`) → per-app scroll/shortcuts/confirmations |
| **M11** | OS Action Executor | [`app_control/executor.py`](app_control/executor.py) | Executes `FusedIntent` via `pyautogui`, clipboard paste, and `--dry-run` logging |
| **M12** | Confirmation Gate | [`app_control/confirmation_gate.py`](app_control/confirmation_gate.py) | Two-stage safety gate (`PENDING` → voice `"yes"` / left-click / timeout cancel) |
| **M13–M14** | Thread Coordinator | [`fusion/coordinator.py`](fusion/coordinator.py) | Orchestrates vision/audio threads, graceful modality degradation, confidence filtering |
| **M15** | Evaluation Harness | [`evaluation/harness.py`](evaluation/harness.py) | Logs latency & accuracy to JSONL (`logs/eval.jsonl`), computes P95/mean/accuracy, exports CSV |

Supporting infrastructure:
- [`config.yaml`](config.yaml) & [`utils/config.py`](utils/config.py) — centralized YAML config with deep-merged defaults
- [`utils/logger.py`](utils/logger.py) — rotating file (`logs/virtual_mouse.log`) + console logging
- [`utils/health_check.py`](utils/health_check.py) — startup hardware & model verification
- [`app_ui/tray.py`](app_ui/tray.py) & [`app_ui/setup_wizard.py`](app_ui/setup_wizard.py) — system tray & first-run setup UI
- [`main.py`](main.py) — CLI flags, global exception hooks, coordinator loop / tray mode

---

## 2. Project Folder Structure

```text
VIRTUAL-MOUSE/
├── main.py                         # Application entry point & global exception hooks
├── version.py                      # Semantic version (__version__ = "0.1.0")
├── config.yaml                     # Master YAML configuration (thresholds, grammar, profiles)
├── requirements.txt                # Dependencies (core + tray + pytest/cov)
├── CHANGELOG.md                    # Release history
├── USER_GUIDE.md                   # End-user guide
├── DEVELOPER_GUIDE.md              # This guide
├── vision/                         # M1–M4: Webcam capture, landmarks, classifier, activation
├── audio/                          # M5–M8: Mic capture, VAD, mode controller, Vosk, Whisper
├── fusion/                         # M9, M13–M14: Command fusion engine & thread coordinator
├── app_control/                    # M10–M12: App profiles, OS executor, confirmation gate
├── app_ui/                         # System tray icon & first-run setup wizard
├── evaluation/                     # M15: Latency/accuracy JSONL evaluation harness
├── utils/                          # YAML config loader, rotating logger, startup health check
├── scripts/
│   ├── build.py                    # PyInstaller one-folder EXE builder (VirtualMouse.spec)
│   └── first_run.py                # Model downloader (%APPDATA%\VirtualMouse\models\)
├── tests/
│   ├── sample_data/                # Pre-recorded landmark JSON sequences & WAV audio clips
│   └── test_*.py                   # Unit, integration, and dry-run smoke tests (186 tests)
└── .github/workflows/
    ├── ci.yml                      # Flake8 + pytest/coverage (Python 3.10 & 3.11) + EXE build
    └── release.yml                 # Tag-triggered GitHub Release builder
```

---

## 3. How to Add a New Hand Gesture

1. **Register the gesture enum** in [`vision/gesture_classifier.py`](vision/gesture_classifier.py):
   Add a member to `GestureType` (e.g., `SCROLL_UP = "scroll_up"`).
2. **Add classification logic** in `AdaptiveGestureClassifier.predict()` (or train/supply an `sklearn` model predicting that `GestureType.value`):
   Compute geometric ratios from `landmarks.normalized` and `get_finger_states()`, scaled by `landmarks.palm_size`.
3. **Map the gesture in M4 & M9:**
   - Update [`vision/activation_control.py`](vision/activation_control.py) (`ControlAction` and `ActivationController.process()`) if the gesture needs cooldowns or spatial coordinates.
   - Update [`fusion/engine.py`](fusion/engine.py) (`FusionEngine.process_vision()`) to emit the desired `IntentType`.
4. **Add tests:** Add a synthetic landmark pose test in `tests/test_01_vision.py` and/or `tests/test_08_integration.py`.

---

## 4. How to Add a New Voice Command

### Quick Way (Config-Only — for Existing `CommandAction`s)
Add a phrase entry under `audio.command_grammar` in [`config.yaml`](config.yaml):
```yaml
    - phrase: "zoom in"
      action: scroll_up
      args: {}
```

### Full Way (New Action End-to-End)
1. **Add `CommandAction`** in [`audio/intent_parser.py`](audio/intent_parser.py) (e.g., `ZOOM_IN = "zoom_in"`) and add the default phrase in `_GRAMMAR` (and in `config.yaml`).
2. **Add `IntentType`** in [`fusion/engine.py`](fusion/engine.py) and map `CommandAction.ZOOM_IN -> IntentType.ZOOM_IN` in `_COMMAND_ACTION_TO_INTENT`.
3. **Implement OS execution** in [`app_control/executor.py`](app_control/executor.py) by adding `IntentType.ZOOM_IN: self._zoom_in` to the `dispatch` dict in `OSActionExecutor.execute()`.
4. **Optional confirmation:** If the action is destructive, add its string value (`"zoom_in"`) to `app_control.always_confirm_actions` in `config.yaml` or a specific profile's `requires_confirm`.
5. **Add unit tests** in `tests/test_02_audio.py`, `tests/test_03_fusion.py`, and `tests/test_04_app_control.py`.

---

## 5. How to Add a New Application Profile

### Config-Only (Recommended)
Add a block under `app_control.profiles` in [`config.yaml`](config.yaml):
```yaml
  profiles:
    discord:
      pattern: "discord"
      name: Discord
      scroll_lines: 4
      requires_confirm: ["close_window"]
      supports_direct_type: true
      shortcuts:
        mute: ["ctrl", "shift", "m"]
        close_window: ["alt", "f4"]
```
`AppProfileRegistry.load_from_config()` automatically compiles `pattern` as a case-insensitive regex against the foreground `.exe` name and merges `shortcuts` onto `DEFAULT_PROFILE.shortcuts`.

### Built-In Code Profile
To ship a built-in default in Python, define an `AppProfile` instance in [`app_control/app_profiles.py`](app_control/app_profiles.py) and append `(re.compile(r"..."), MY_PROFILE)` to `_EXE_PROFILE_MAP`.

---

## 6. Running Tests, Coverage & Packaging

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Run full test suite (186 unit, integration, and dry-run smoke tests)
python -m pytest tests\ -v

# Run with module coverage report
python -m pytest tests\ --cov=vision --cov=audio --cov=fusion --cov=app_control --cov=evaluation --cov=utils --cov=main --cov-report=term-missing

# Regenerate pre-recorded sample landmark & WAV audio fixtures
python tests\sample_data\generate_samples.py

# Run app in safe dry-run mode (logs intents without moving/clicking mouse)
python main.py --no-window --dry-run

# Build standalone Windows bundle (dist/VirtualMouse/VirtualMouse.exe)
python scripts\build.py
```

### Coding Conventions
- Never hardcode thresholds, paths, grammar rules, or shortcuts in Python modules—put defaults in `DEFAULT_CONFIG` (`utils/config.py`) and values in `config.yaml`.
- Use `get_logger(__name__)` from `utils/logger.py` instead of `print()`. (Enforced by `test_no_print_statements_in_runtime_code`.)
- Keep `ConfirmationGate` active on destructive actions (`close_window`, `delete`) and never bypass `dry_run` checks in `OSActionExecutor`.
