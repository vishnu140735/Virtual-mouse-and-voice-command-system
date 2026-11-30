"""Tests for post-Phase-11 audit fixes: tray restart, open/send/delete, Whisper path."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from app_control.app_profiles import DEFAULT_PROFILE, AppProfileRegistry
from app_control.confirmation_gate import ConfirmationGate, GateState
from audio.dictation import DictationEngine
from audio.intent_parser import CommandAction, _match_grammar
from fusion.coordinator import SystemConfig, ThreadCoordinator
from fusion.engine import FusedIntent, FusionEngine, IntentSource, IntentType
from vision.landmarks import HandLandmarkExtractor


def test_hand_landmark_extractor_reopen_after_close():
    fake_hands_cls = MagicMock()
    fake_mp = MagicMock()
    fake_mp.solutions.hands.Hands = fake_hands_cls

    with patch("vision.landmarks.mp", fake_mp):
        extractor = HandLandmarkExtractor()
        assert extractor.is_ready is True
        extractor.close()
        assert extractor.is_ready is False
        assert extractor.reopen() is True
        assert extractor.is_ready is True


def test_coordinator_reopens_extractor_on_restart():
    cfg = SystemConfig(enable_evaluation=False, enable_audio=False)
    coord = ThreadCoordinator(cfg)
    coord._capture = MagicMock()
    coord._capture.start.return_value = True
    coord._capture.read_frame.return_value = None
    coord._extractor = MagicMock()
    coord._extractor.is_ready = False
    coord._extractor.reopen.side_effect = lambda: setattr(coord._extractor, "is_ready", True) or True

    coord.start()
    try:
        coord._extractor.reopen.assert_called_once()
        assert coord.vision_active is True
    finally:
        coord.stop()


def test_open_app_send_and_delete_grammar_and_fusion():
    fusion = FusionEngine()

    open_intent = _match_grammar("open claude")
    assert open_intent.action == CommandAction.OPEN_APP
    assert open_intent.args["app"] == "claude"
    assert fusion.process_audio_command(open_intent).intent_type == IntentType.OPEN_APP

    launch_intent = _match_grammar("launch notepad")
    assert launch_intent.action == CommandAction.OPEN_APP
    assert launch_intent.args["app"] == "notepad"

    send_intent = _match_grammar("send it")
    assert send_intent.action == CommandAction.SEND
    assert fusion.process_audio_command(send_intent).intent_type == IntentType.SEND

    del_intent = _match_grammar("delete that")
    assert del_intent.action == CommandAction.DELETE
    assert fusion.process_audio_command(del_intent).intent_type == IntentType.DELETE


def test_confirmation_gate_protects_send_delete_and_close():
    stub = MagicMock()
    reg = MagicMock(spec=AppProfileRegistry)
    reg.get_active_profile.return_value = DEFAULT_PROFILE
    gate = ConfirmationGate(executor=stub, registry=reg, always_confirm=[])

    for itype in (IntentType.CLOSE_WINDOW, IntentType.SEND, IntentType.DELETE):
        state = gate.handle(FusedIntent(intent_type=itype, source=IntentSource.AUDIO))
        assert state == GateState.PENDING
        stub.execute.assert_not_called()
        gate.cancel()


def test_dictation_resolves_appdata_whisper_fallback(tmp_path):
    alt_dir = tmp_path / "VirtualMouse" / "models" / "faster-whisper-tiny"
    alt_dir.mkdir(parents=True)
    (alt_dir / "model.bin").write_bytes(b"stub")

    with patch.dict("os.environ", {"APPDATA": str(tmp_path)}):
        resolved = DictationEngine._resolve_download_root(
            str(tmp_path / "missing_local_whisper"), "tiny"
        )
    assert resolved == str(alt_dir)
