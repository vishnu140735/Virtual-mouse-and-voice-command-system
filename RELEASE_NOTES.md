# Release Notes — Virtual Mouse & Voice Control `v1.0.0`

**Release Date:** 2026-11-30  
**Target Platform:** Windows 10 / Windows 11 (64-bit), Python 3.10+

## Highlights

Virtual Mouse `v1.0.0` is a complete, production-ready hands-free desktop interaction system combining **webcam hand gesture tracking** with **offline voice commands and speech dictation**.

### What Was Built Across All Phases

1. **Vision Pipeline (M1–M4):** OpenCV frame capture & brightness estimation, MediaPipe 21-point hand landmarks (`HandLandmarker` Tasks API + legacy fallback), scale-invariant adaptive gesture classification (cursor move, left click, right click, drag-and-drop, open palm, fist), and open-palm/fist activation state gating with exponential cursor smoothing and deadzone filtering.
2. **Audio Pipeline (M5–M8):** Low-latency `sounddevice` 16 kHz capture, adaptive energy Voice Activity Detection (VAD), `IDLE` / `COMMAND` / `DICTATION` mode controller, offline Vosk command grammar (20+ commands), and async `faster-whisper` Tiny dictation engine.
3. **Command Fusion & Thread Coordination (M9, M13–M14):** Unified `FusedIntent` stream with 200 ms audio-command suppression of conflicting gesture clicks, plus resilient multi-threaded orchestration.
4. **Windows Application Control & Safety Gate (M10–M12):** Per-app profiles (Browser, VS Code, Text Editor, Media Player, File Explorer, Default), safe `pyautogui` + stdin clipboard execution, and an unbypassable two-stage `ConfirmationGate` for destructive actions (`close_window`, `delete`).
5. **Evaluation Harness (M15):** Structured JSONL latency/accuracy logging (`logs/eval.jsonl`), P95/mean/accuracy summaries, and CSV export.
6. **Robustness, Testing & CI:** Master `config.yaml`, rotating file logging with zero `print()` calls, startup health checks, graceful fallback (gesture-only / audio-only), global crash cleanup hooks, pre-recorded landmark & WAV audio integration tests, `--dry-run` smoke test, and GitHub Actions CI across Python 3.10 & 3.11.
7. **Packaging, Desktop UX & Documentation:** Windows system tray controller (`pystray`), first-run setup wizard downloading offline AI models to `%APPDATA%\VirtualMouse\models\`, PyInstaller bundle (`scripts/build.py`), opt-in login auto-start, startup update notifications, `USER_GUIDE.md`, and `DEVELOPER_GUIDE.md`.

### Security & Privacy Notes
- All speech recognition, dictation, and hand tracking run **100% locally and offline**.
- Telemetry is **not** included or transmitted.
- Camera and microphone streams remain closed until tracking starts and are released immediately when stopped or on exit.
- Confirmation gate enforces explicit voice or left-click confirmation on destructive actions and rejects malformed intents.
