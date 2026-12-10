"""Main application entry point.

Wires configuration, structured logging, startup health checks, global
exception handling, and the ThreadCoordinator -> ConfirmationGate loop.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import time
from typing import Optional

import cv2

from app_control.confirmation_gate import GateState
from app_ui.dashboard import BentoDashboard
from app_ui.hud import FloatingHUD
from app_ui.settings_dialog import open_cheat_sheet_dialog, open_settings_dialog
from app_ui.setup_wizard import is_first_run, run_setup_wizard
from app_ui.tray import TrayController
from audio.mode_controller import AudioMode
from fusion.coordinator import SystemConfig, ThreadCoordinator
from fusion.engine import IntentType
from utils.autostart import is_autostart_enabled, set_autostart
from utils.config import load_config
from utils.health_check import run_health_check
from utils.logger import get_logger, setup_logging
from utils.sound_feedback import SoundCue, SoundFeedback
from utils.updater import check_for_updates
from version import __version__

_QUIT_KEY_MAP = {
    "q": ord("q"),
    "esc": 27,
    "escape": 27,
}


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Virtual Mouse - Main Application")
    p.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    p.add_argument("--camera", type=int, default=None, help="Override webcam index")
    p.add_argument("--no-window", action="store_true", help="Disable debug window")
    p.add_argument("--legacy-window", action="store_true", help="Use raw OpenCV preview instead of Bento UI")
    p.add_argument("--ui", action="store_true", help="Launch white asymmetrical Bento dashboard UI")
    p.add_argument("--no-hud", action="store_true", help="Disable floating status HUD")
    p.add_argument("--no-sound", action="store_true", help="Disable audio chime feedback")
    p.add_argument("--no-eval", action="store_true", help="Disable evaluation logging")
    p.add_argument("--no-audio", action="store_true", help="Vision-only mode (no mic)")
    p.add_argument("--no-vision", action="store_true", help="Audio-only mode (no webcam)")
    p.add_argument("--dry-run", action="store_true", help="Log intents without executing OS actions")
    p.add_argument("--tray", action="store_true", help="Run with Windows system tray icon")
    p.add_argument("--no-tray", action="store_true", help="Disable system tray icon even in packaged EXE")
    p.add_argument("--wizard", action="store_true", help="Run first-run setup wizard before starting")
    p.add_argument("--skip-wizard", action="store_true", help="Skip first-run setup wizard")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p.parse_args(argv)


def install_global_exception_handlers(
    cleanup_cb=None,
) -> None:
    """Install process-wide exception hooks that log full tracebacks and clean up."""
    logger = get_logger("exception_handler")

    def _sys_excepthook(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        logger.critical(
            "Unhandled exception; shutting down cleanly.",
            exc_info=(exc_type, exc_value, exc_tb),
        )
        if cleanup_cb is not None:
            try:
                cleanup_cb()
            except Exception as cleanup_exc:
                logger.error("Cleanup during crash failed: %s", cleanup_exc)

    def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
        logger.critical(
            "Unhandled exception in thread '%s'.",
            getattr(args.thread, "name", "unknown"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = _sys_excepthook
    threading.excepthook = _thread_excepthook


def run(args: argparse.Namespace) -> int:
    """Initialize config, logging, health checks, and run main loop."""
    raw_cfg = load_config(args.config)
    log_cfg = raw_cfg.get("logging", {})
    setup_logging(
        log_file=str(log_cfg.get("log_file", "logs/virtual_mouse.log")),
        level=str(log_cfg.get("level", "INFO")),
        max_bytes=int(log_cfg.get("max_bytes", 5 * 1024 * 1024)),
        backup_count=int(log_cfg.get("backup_count", 3)),
        force=True,
    )
    logger = get_logger("main")

    config = SystemConfig.from_yaml_dict(raw_cfg)
    if args.camera is not None:
        config.camera_index = args.camera
    if args.no_window:
        config.show_debug_window = False
    if args.no_eval:
        config.enable_evaluation = False
    if args.no_audio:
        config.enable_audio = False
    if args.no_vision:
        config.enable_vision = False
    if args.dry_run:
        config.dry_run = True

    is_frozen = getattr(sys, "frozen", False)
    should_run_wizard = args.wizard or (is_frozen and is_first_run() and not args.skip_wizard)
    if should_run_wizard:
        run_setup_wizard(raw_cfg, headless=args.no_window)

    deploy_cfg = raw_cfg.get("deployment", {})
    if deploy_cfg.get("autostart_on_login", False):
        set_autostart(True)
    if deploy_cfg.get("check_updates_on_startup", True) and deploy_cfg.get("github_repo"):
        threading.Thread(
            target=check_for_updates,
            kwargs={"github_repo": str(deploy_cfg.get("github_repo", ""))},
            daemon=True,
            name="update-check",
        ).start()

    use_tray = (args.tray or is_frozen) and not args.no_tray

    health = run_health_check(
        raw_cfg,
        enable_audio=config.enable_audio,
        enable_vision=config.enable_vision,
    )
    if not health.can_start:
        logger.error(
            "Startup aborted: required hardware/models unavailable (%s).",
            "; ".join(health.missing_items) or "none",
        )
        return 1

    coordinator: Optional[ThreadCoordinator] = None
    hud: Optional[FloatingHUD] = None

    def _cleanup() -> None:
        if hud is not None:
            hud.stop()
        if coordinator is not None:
            coordinator.stop()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    install_global_exception_handlers(cleanup_cb=_cleanup)

    display_cfg = raw_cfg.get("display", {})
    sound = SoundFeedback(
        enabled=bool(display_cfg.get("audio_feedback", True)) and not args.no_sound
    )
    use_bento_ui = (
        (config.show_debug_window or args.ui)
        and not use_tray
        and not args.no_window
        and not args.legacy_window
    )
    use_hud = (
        bool(display_cfg.get("show_hud", True))
        and not args.no_hud
        and not args.no_window
        and not use_bento_ui
    )
    if use_hud:
        hud = FloatingHUD(
            opacity=float(display_cfg.get("hud_opacity", 0.88)),
            position=str(display_cfg.get("hud_position", "top-right")),
        )
        hud.start()

    coordinator = ThreadCoordinator(config)
    vision_state_cache = {"active": False}

    def _on_vision_update(active: bool, gesture: str, hold_progress: float = 0.0) -> None:
        if hud is not None:
            hud.set_vision_state(active, gesture, hold_progress=hold_progress)
        if active != vision_state_cache["active"]:
            vision_state_cache["active"] = active
            sound.play(SoundCue.ACTIVATED if active else SoundCue.DEACTIVATED)

    def _on_audio_mode_update(mode: str) -> None:
        if hud is not None:
            hud.set_audio_mode(mode)
        cue = {
            "command": SoundCue.MODE_COMMAND,
            "dictation": SoundCue.MODE_DICTATION,
            "idle": SoundCue.MODE_IDLE,
        }.get(mode)
        if cue is not None:
            sound.play(cue)

    coordinator.on_vision_update = _on_vision_update
    coordinator.on_audio_mode_update = _on_audio_mode_update

    def on_gate_state_change(state: GateState, intent) -> None:
        if state == GateState.PENDING:
            action_name = intent.intent_type.value if intent else "unknown"
            sound.play(SoundCue.CONFIRM_PENDING)
            if hud is not None:
                hud.set_confirm_pending(action_name, timeout_sec=config.confirm_timeout_sec)
            logger.info(
                "Confirmation required for '%s'. Say 'yes/confirm' or left-click to proceed, "
                "or say 'no/cancel' to abort.",
                action_name,
            )
        elif state == GateState.CONFIRMED:
            sound.play(SoundCue.CONFIRMED)
            if hud is not None:
                hud.set_confirm_pending(None)
                hud.set_toast("Confirmed & Executed", duration_sec=1.5)
            logger.info("Confirmed action executed.")
        elif state == GateState.IDLE:
            sound.play(SoundCue.CANCELLED)
            if hud is not None:
                hud.set_confirm_pending(None)
                hud.set_toast("Action Cancelled", duration_sec=1.5)
            logger.info("Pending action cancelled/cleared.")

    coordinator.gate.on_state_change = on_gate_state_change

    quit_keys = {
        _QUIT_KEY_MAP.get(str(k).lower(), ord(str(k).lower()[0]))
        for k in raw_cfg.get("hotkeys", {}).get("quit_keys", ["q", "esc"])
        if str(k)
    }

    logger.info(
        "Starting Virtual Mouse v%s (open palm=activate, fist=deactivate, "
        "'command mode'=voice commands, 'type mode'=dictation).",
        __version__,
    )

    if use_tray:
        return _run_tray_mode(coordinator, raw_cfg, logger, _cleanup, sound=sound, config_path=args.config)

    if (config.show_debug_window or args.ui) and not args.no_window and not args.legacy_window:
        return _run_bento_ui_mode(
            coordinator,
            config,
            raw_cfg,
            hud=hud,
            sound=sound,
            logger=logger,
            cleanup_cb=_cleanup,
            config_path=args.config,
        )

    try:
        coordinator.start()
    except Exception as exc:
        logger.critical("Failed to start ThreadCoordinator: %s", exc, exc_info=True)
        _cleanup()
        return 1

    try:
        while True:
            intent = coordinator.get_intent(timeout=0.005)
            if intent is not None and intent.intent_type != IntentType.NONE:
                coordinator.gate.handle(intent)

            if config.show_debug_window and coordinator.vision_active:
                frame = coordinator.get_last_frame()
                if frame is not None:
                    if coordinator.gate.state == GateState.PENDING:
                        pending = coordinator.gate.pending_intent
                        label = f"CONFIRM: {pending.intent_type.value if pending else '?'}"
                        cv2.putText(
                            frame,
                            label,
                            (10, frame.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 0, 255),
                            2,
                        )
                    cv2.imshow("Virtual Mouse (Q / ESC to quit)", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in quit_keys:
                    logger.info("Quit key pressed; exiting.")
                    break
            else:
                time.sleep(0.01)

    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C).")
    except Exception as exc:
        logger.critical("Unhandled runtime error in main loop: %s", exc, exc_info=True)
        return 1
    finally:
        _cleanup()
        if coordinator.harness:
            coordinator.harness.print_report()
        logger.info("Virtual Mouse stopped.")

    return 0


def _run_tray_mode(
    coordinator: ThreadCoordinator,
    raw_cfg: dict,
    logger,
    cleanup_cb,
    sound: Optional[SoundFeedback] = None,
    config_path: Optional[str] = None,
) -> int:
    """Run coordinator loop in a background thread controlled by the Windows system tray."""
    stop_loop = threading.Event()
    worker_ref: dict[str, Optional[threading.Thread]] = {"thread": None}

    def _drain_intents() -> None:
        while not stop_loop.is_set():
            intent = coordinator.get_intent(timeout=0.01)
            if intent is not None and intent.intent_type != IntentType.NONE:
                coordinator.gate.handle(intent)

    def _on_start() -> bool:
        try:
            stop_loop.clear()
            coordinator.start()
            t = threading.Thread(target=_drain_intents, daemon=True, name="tray-dispatch")
            t.start()
            worker_ref["thread"] = t
            return True
        except Exception as exc:
            logger.error("Could not start tracking from tray: %s", exc)
            return False

    def _on_stop() -> None:
        stop_loop.set()
        coordinator.stop()
        t = worker_ref.get("thread")
        if t and t.is_alive():
            t.join(timeout=2.0)

    def _on_quit() -> None:
        _on_stop()
        cleanup_cb()

    def _apply_live_settings(updated_cfg: dict) -> None:
        v = updated_cfg.get("vision", {})
        d = updated_cfg.get("display", {})
        coordinator._classifier.base_pinch_ratio = float(v.get("base_pinch_ratio", 0.35))
        coordinator._activation_ctrl.activate_hold_sec = float(v.get("activate_hold_sec", 0.5))
        coordinator._activation_ctrl.deactivate_hold_sec = float(v.get("deactivate_hold_sec", 0.5))
        coordinator._activation_ctrl.pinch_stabilize = bool(v.get("pinch_stabilize", True))
        smoother = coordinator._activation_ctrl.smoother
        smoother.deadzone_px = int(v.get("cursor_deadzone_px", 3))
        smoother.adaptive_1euro = bool(v.get("adaptive_1euro", True))
        smoother._filter_x.min_cutoff = float(v.get("one_euro_min_cutoff", 1.2))
        smoother._filter_y.min_cutoff = float(v.get("one_euro_min_cutoff", 1.2))
        if sound is not None:
            sound.enabled = bool(d.get("audio_feedback", True))
        vad = updated_cfg.get("audio", {}).get("vad", {})
        coordinator._vad_pipeline.update_vad_settings(
            mic_gain=vad.get("mic_gain"),
            speech_prob_threshold=vad.get("speech_prob_threshold"),
        )
        logger.info("Applied live settings from Settings dialog.")

    tray = TrayController(
        on_start=_on_start,
        on_stop=_on_stop,
        on_quit=_on_quit,
        on_settings=lambda: open_settings_dialog(config_path, on_apply=_apply_live_settings),
        on_cheat_sheet=open_cheat_sheet_dialog,
        on_wizard=lambda: run_setup_wizard(raw_cfg),
        on_toggle_autostart=lambda enabled: set_autostart(enabled),
        autostart_checked=is_autostart_enabled,
        on_check_updates=lambda: check_for_updates(
            github_repo=str(raw_cfg.get("deployment", {}).get("github_repo", ""))
        ),
        log_dir=str(Path(raw_cfg.get("logging", {}).get("log_file", "logs/virtual_mouse.log")).parent),
    )
    tray.run_blocking(start_immediately=True)
    return 0


def _run_bento_ui_mode(
    coordinator: ThreadCoordinator,
    config: SystemConfig,
    raw_cfg: dict,
    hud: Optional[FloatingHUD],
    sound: SoundFeedback,
    logger,
    cleanup_cb,
    config_path: Optional[str] = None,
) -> int:
    """Run the application with the minimalist white asymmetrical Bento dashboard."""
    stop_loop = threading.Event()
    tracking_lock = threading.Lock()
    tracking_state = {"running": False}
    vision_state_cache = {"active": False}

    def _apply_live_settings(updated_cfg: dict) -> None:
        v = updated_cfg.get("vision", {})
        d = updated_cfg.get("display", {})
        coordinator._classifier.base_pinch_ratio = float(v.get("base_pinch_ratio", 0.35))
        coordinator._activation_ctrl.activate_hold_sec = float(v.get("activate_hold_sec", 0.5))
        coordinator._activation_ctrl.deactivate_hold_sec = float(v.get("deactivate_hold_sec", 0.5))
        coordinator._activation_ctrl.pinch_stabilize = bool(v.get("pinch_stabilize", True))
        smoother = coordinator._activation_ctrl.smoother
        smoother.deadzone_px = int(v.get("cursor_deadzone_px", 3))
        smoother.adaptive_1euro = bool(v.get("adaptive_1euro", True))
        smoother._filter_x.min_cutoff = float(v.get("one_euro_min_cutoff", 1.2))
        smoother._filter_y.min_cutoff = float(v.get("one_euro_min_cutoff", 1.2))
        sound.enabled = bool(d.get("audio_feedback", True))
        vad = updated_cfg.get("audio", {}).get("vad", {})
        coordinator._vad_pipeline.update_vad_settings(
            mic_gain=vad.get("mic_gain"),
            speech_prob_threshold=vad.get("speech_prob_threshold"),
        )

    def _toggle_tracking() -> bool:
        with tracking_lock:
            if tracking_state["running"]:
                coordinator.stop()
                tracking_state["running"] = False
                dashboard.push_event("Tracking paused")
            else:
                try:
                    coordinator.start()
                    tracking_state["running"] = True
                    dashboard.push_event("Tracking started")
                except Exception as exc:
                    logger.error("Could not start tracking: %s", exc)
                    dashboard.push_event(f"Start failed: {exc}")
                    tracking_state["running"] = False
            return tracking_state["running"]

    def _set_audio_mode(mode_name: str) -> None:
        try:
            coordinator._mode_ctrl.set_mode(AudioMode(mode_name), reason="ui_button")
        except Exception as exc:
            logger.warning("Could not switch mode to %s: %s", mode_name, exc)

    def _confirm_gate(approved: bool) -> None:
        if approved:
            coordinator.gate.confirm()
        else:
            coordinator.gate.cancel()

    dashboard = BentoDashboard(
        on_toggle_tracking=_toggle_tracking,
        on_set_audio_mode=_set_audio_mode,
        on_confirm_gate=_confirm_gate,
        on_open_settings=lambda: open_settings_dialog(config_path, on_apply=_apply_live_settings),
        on_open_cheat_sheet=open_cheat_sheet_dialog,
        on_quit=lambda: stop_loop.set(),
    )

    def _on_vision_update(active: bool, gesture: str, hold_progress: float = 0.0) -> None:
        dashboard.set_vision_state(active, gesture, hold_progress=hold_progress)
        if hud is not None:
            hud.set_vision_state(active, gesture, hold_progress=hold_progress)
        if active != vision_state_cache["active"]:
            vision_state_cache["active"] = active
            sound.play(SoundCue.ACTIVATED if active else SoundCue.DEACTIVATED)
            dashboard.push_event("Vision ACTIVE" if active else "Vision PAUSED")

    def _on_audio_mode_update(mode: str) -> None:
        dashboard.set_audio_mode(mode)
        if hud is not None:
            hud.set_audio_mode(mode)
        cue = {
            "command": SoundCue.MODE_COMMAND,
            "dictation": SoundCue.MODE_DICTATION,
            "idle": SoundCue.MODE_IDLE,
        }.get(mode)
        if cue is not None:
            sound.play(cue)
        dashboard.push_event(f"Voice mode -> {mode.upper()}")

    def _on_gate_change(state: GateState, intent) -> None:
        if state == GateState.PENDING:
            action_name = intent.intent_type.value if intent else "unknown"
            sound.play(SoundCue.CONFIRM_PENDING)
            dashboard.set_confirm_pending(action_name, timeout_sec=config.confirm_timeout_sec)
            if hud is not None:
                hud.set_confirm_pending(action_name, timeout_sec=config.confirm_timeout_sec)
            dashboard.push_event(f"Confirm pending: {action_name}")
        elif state == GateState.CONFIRMED:
            sound.play(SoundCue.CONFIRMED)
            dashboard.set_confirm_pending(None)
            if hud is not None:
                hud.set_confirm_pending(None)
                hud.set_toast("Confirmed & Executed", duration_sec=1.5)
            dashboard.push_event("Confirmed & Executed")
        elif state == GateState.IDLE:
            sound.play(SoundCue.CANCELLED)
            dashboard.set_confirm_pending(None)
            if hud is not None:
                hud.set_confirm_pending(None)
                hud.set_toast("Action Cancelled", duration_sec=1.5)

    coordinator.on_vision_update = _on_vision_update
    coordinator.on_audio_mode_update = _on_audio_mode_update
    coordinator.gate.on_state_change = _on_gate_change

    try:
        coordinator.start()
        tracking_state["running"] = True
        dashboard.set_tracking_running(True)
        dashboard.push_event(
            f"Started (vision={coordinator.vision_active}, audio={coordinator.audio_active})"
        )
    except Exception as exc:
        logger.warning("Initial coordinator start degraded (%s); opening UI paused.", exc)
        tracking_state["running"] = False
        dashboard.set_tracking_running(False)
        dashboard.push_event(f"Hardware unavailable: {exc}")

    def _pump_loop() -> None:
        last_app_poll = 0.0
        while not stop_loop.is_set():
            if tracking_state["running"]:
                intent = coordinator.get_intent(timeout=0.01)
                if intent is not None and intent.intent_type != IntentType.NONE:
                    coordinator.gate.handle(intent)
                    if intent.intent_type not in (
                        IntentType.CURSOR_MOVE,
                        IntentType.DRAG_MOVE,
                        IntentType.ACTIVATION_ON,
                        IntentType.ACTIVATION_OFF,
                    ):
                        if intent.raw_transcript:
                            dashboard.push_event(
                                f"{intent.source.value}: {intent.intent_type.value} ({intent.raw_transcript})"
                            )
                        else:
                            dashboard.push_event(f"{intent.source.value}: {intent.intent_type.value}")
                frame = coordinator.get_last_frame()
                if frame is not None:
                    dashboard.push_frame(frame)
                dashboard.set_audio_level(coordinator.audio_level)
                now = time.monotonic()
                if now - last_app_poll >= 1.0:
                    last_app_poll = now
                    try:
                        profile = coordinator.gate.registry.get_active_profile()
                        dashboard.set_active_app(profile.name)
                    except Exception:
                        pass
            else:
                time.sleep(0.05)

    pump_thread = threading.Thread(target=_pump_loop, daemon=True, name="bento-pump")
    pump_thread.start()

    try:
        dashboard.run_blocking()
    finally:
        stop_loop.set()
        pump_thread.join(timeout=1.5)
        cleanup_cb()
        if coordinator.harness:
            coordinator.harness.print_report()
        logger.info("Virtual Mouse Bento UI stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(run(parse_args()))
