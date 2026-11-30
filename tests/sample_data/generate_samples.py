"""Generator for deterministic pre-recorded sample landmark and audio fixtures."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import wave

BASE = Path(__file__).parent
LM_DIR = BASE / "landmarks"
AUDIO_DIR = BASE / "audio"


def _base_hand() -> list[list[float]]:
    pts = [[0.5, 0.7, 0.0] for _ in range(21)]
    pts[0] = [0.5, 0.8, 0.0]   # WRIST
    pts[5] = [0.44, 0.60, 0.0]  # INDEX_MCP
    pts[9] = [0.50, 0.60, 0.0]  # MIDDLE_MCP
    pts[13] = [0.55, 0.61, 0.0]
    pts[17] = [0.60, 0.65, 0.0]  # PINKY_MCP

    # PIPs
    pts[3] = [0.55, 0.66, 0.0]   # THUMB_IP
    pts[6] = [0.46, 0.62, 0.0]   # INDEX_PIP
    pts[10] = [0.50, 0.62, 0.0]  # MIDDLE_PIP
    pts[14] = [0.54, 0.62, 0.0]  # RING_PIP
    pts[18] = [0.58, 0.63, 0.0]  # PINKY_PIP

    # Default folded tips
    pts[4] = [0.57, 0.65, 0.0]   # THUMB_TIP
    pts[8] = [0.48, 0.68, 0.0]   # INDEX_TIP
    pts[12] = [0.50, 0.68, 0.0]  # MIDDLE_TIP
    pts[16] = [0.53, 0.68, 0.0]  # RING_TIP
    pts[20] = [0.56, 0.68, 0.0]  # PINKY_TIP
    return pts


def _pose(kind: str, dx: float = 0.0, dy: float = 0.0) -> list[list[float]]:
    pts = _base_hand()
    if kind == "open_palm":
        pts[4] = [0.35, 0.60, 0.0]
        pts[8] = [0.44, 0.35, 0.0]
        pts[12] = [0.50, 0.32, 0.0]
        pts[16] = [0.56, 0.35, 0.0]
        pts[20] = [0.62, 0.40, 0.0]
    elif kind == "move":
        pts[8] = [0.45 + dx, 0.35 + dy, 0.0]
    elif kind in ("left_click", "drag"):
        pts[8] = [0.45 + dx, 0.45 + dy, 0.0]
        pts[4] = [0.46 + dx, 0.46 + dy, 0.0]
    elif kind == "right_click":
        pts[8] = [0.48, 0.35, 0.0]
        pts[12] = [0.51, 0.36, 0.0]
    elif kind == "fist":
        pass
    return pts


def _write_wav(path: Path, segments: list[tuple[float, float]], sample_rate: int = 16000) -> None:
    """Write a 16-bit mono PCM WAV with specified (duration_sec, amplitude) segments."""
    frames = bytearray()
    freq = 220.0
    t_idx = 0
    for dur, amp in segments:
        count = int(dur * sample_rate)
        for _ in range(count):
            val = amp * math.sin(2.0 * math.pi * freq * (t_idx / sample_rate))
            pcm = max(-32768, min(32767, int(val * 32767)))
            frames.extend(struct.pack("<h", pcm))
            t_idx += 1
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def generate_all() -> None:
    LM_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    sequences = {
        "activation_and_move.json": [
            {"t": 0.0, "brightness": 128.0, "expected_gesture": "open_palm", "landmarks": _pose("open_palm")},
            {"t": 0.6, "brightness": 128.0, "expected_gesture": "open_palm", "landmarks": _pose("open_palm")},
            {"t": 0.8, "brightness": 128.0, "expected_gesture": "move", "landmarks": _pose("move", 0.0, 0.0)},
            {"t": 1.0, "brightness": 128.0, "expected_gesture": "move", "landmarks": _pose("move", 0.05, -0.05)},
        ],
        "pinch_click_and_drag.json": [
            {"t": 0.0, "brightness": 120.0, "expected_gesture": "left_click", "landmarks": _pose("left_click")},
            {"t": 0.5, "brightness": 120.0, "expected_gesture": "drag", "landmarks": _pose("drag", 0.04, 0.02)},
            {"t": 0.7, "brightness": 120.0, "expected_gesture": "move", "landmarks": _pose("move", 0.06, 0.03)},
        ],
        "right_click_and_deactivate.json": [
            {"t": 0.0, "brightness": 70.0, "expected_gesture": "right_click", "landmarks": _pose("right_click")},
            {"t": 0.4, "brightness": 70.0, "expected_gesture": "fist", "landmarks": _pose("fist")},
            {"t": 1.0, "brightness": 70.0, "expected_gesture": "fist", "landmarks": _pose("fist")},
        ],
    }
    for name, payload in sequences.items():
        (LM_DIR / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    audio_manifest = [
        {
            "file": "scroll_down.wav",
            "mode": "command",
            "transcript": "scroll down",
            "expected_action": "scroll_down",
            "expected_intent": "scroll_down",
            "segments": [[0.2, 0.0005], [0.4, 0.45], [0.7, 0.0005]],
        },
        {
            "file": "take_screenshot.wav",
            "mode": "command",
            "transcript": "take screenshot",
            "expected_action": "screenshot",
            "expected_intent": "screenshot",
            "segments": [[0.2, 0.0005], [0.5, 0.50], [0.7, 0.0005]],
        },
        {
            "file": "close_tab.wav",
            "mode": "command",
            "transcript": "close tab",
            "expected_action": "close_window",
            "expected_intent": "close_window",
            "segments": [[0.2, 0.0005], [0.35, 0.40], [0.7, 0.0005]],
        },
        {
            "file": "dictation_hello.wav",
            "mode": "dictation",
            "transcript": "hello from virtual mouse",
            "expected_action": None,
            "expected_intent": "text_insert",
            "segments": [[0.2, 0.0005], [0.6, 0.48], [0.7, 0.0005]],
        },
    ]
    for item in audio_manifest:
        _write_wav(AUDIO_DIR / item["file"], item["segments"])

    (AUDIO_DIR / "manifest.json").write_text(
        json.dumps(audio_manifest, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    generate_all()
