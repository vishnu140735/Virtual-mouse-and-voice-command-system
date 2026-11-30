# Changelog

All notable changes to this project will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [v1.0.0] — 2026-11-30

### Added
- **Deployment & Release Readiness (Phase 11):**
  - Opt-in Windows login auto-start (`utils/autostart.py`, off by default, configurable in `config.yaml` and the tray menu)
  - Non-intrusive GitHub Releases startup update checker (`utils/updater.py`) — notifies only, never auto-updates without consent
  - Security pass: stdin-safe clipboard paste (no PowerShell command interpolation), unbypassable `ConfirmationGate` checks on malformed intents and mixed voice phrases, and hardware capture gated strictly behind active coordinator lifecycle
  - Telemetry intentionally omitted (opt-in only, none enabled by default)
- **Documentation (Phase 10):** [USER_GUIDE.md](USER_GUIDE.md), [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md), and [README.md](README.md)
- **Packaging & Desktop UX (Phase 9):** Windows system tray (`app_ui/tray.py`) and first-run setup wizard (`app_ui/setup_wizard.py`)
- **Testing & CI (Phase 8):** Pre-recorded landmark & WAV audio integration tests, `--dry-run` smoke test, Python 3.10/3.11 GitHub Actions matrix with `pytest-cov` coverage
- **Robustness & Config (Phase 7):** Centralized `config.yaml`, rotating file logging (`logs/virtual_mouse.log`), startup health checks, graceful modality degradation, and global exception handlers
- **Core Pipeline (Phases 1–6 / M1–M15):** OpenCV + MediaPipe 21-point hand tracking with adaptive thresholds, `sounddevice` + adaptive VAD + Vosk + `faster-whisper`, command fusion, Windows app profiles (`pywinauto`), OS executor (`pyautogui`), two-stage confirmation gate, evaluation harness, and PyInstaller build

---

## [0.1.0] — 2026-11-30

### Added
- Initial versioned PyInstaller build (`0.1.0`), system tray icon, and first-run setup wizard.
