"""M7: Offline Command Intent Parser using Vosk.

Recognises short spoken commands from a SpeechSegment using a local
Vosk model and maps them to structured CommandIntent objects.

Model download (first run):
  python -c "from audio.intent_parser import download_vosk_model; download_vosk_model()"

Model used: vosk-model-small-en-us-0.15 (~40 MB, runs fully offline)
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)

# Vosk is imported lazily so the module can be loaded without it installed
try:
    from vosk import KaldiRecognizer, Model as VoskModel
    _VOSK_AVAILABLE = True
except ImportError:
    _VOSK_AVAILABLE = False

from audio.capture_vad import SpeechSegment, normalize_speech_samples


# ---------------------------------------------------------------------------
# Intent definitions
# ---------------------------------------------------------------------------

class CommandAction(str, Enum):
    """High-level actions recognised from voice commands."""
    UNKNOWN         = "unknown"
    # Navigation / mouse override
    SCROLL_UP       = "scroll_up"
    SCROLL_DOWN     = "scroll_down"
    SCROLL_LEFT     = "scroll_left"
    SCROLL_RIGHT    = "scroll_right"
    # Window management
    CLOSE_WINDOW    = "close_window"
    MINIMIZE        = "minimize"
    MAXIMIZE        = "maximize"
    SWITCH_TAB      = "switch_tab"
    NEW_TAB         = "new_tab"
    # App control
    OPEN_APP        = "open_app"
    SCREENSHOT      = "screenshot"
    # Editing
    UNDO            = "undo"
    REDO            = "redo"
    COPY            = "copy"
    PASTE           = "paste"
    CUT             = "cut"
    SELECT_ALL      = "select_all"
    SEND            = "send"
    DELETE          = "delete"
    # Mode
    SWITCH_MODE     = "switch_mode"
    # System
    VOLUME_UP       = "volume_up"
    VOLUME_DOWN     = "volume_down"
    MUTE            = "mute"
    PLAY_PAUSE      = "play_pause"


@dataclass
class CommandIntent:
    """Structured output of the intent parser."""
    action: CommandAction
    raw_text: str
    confidence: float
    args: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Grammar: phrase → (action, args) mapping
# ---------------------------------------------------------------------------

_GRAMMAR: list[tuple[str, CommandAction, dict]] = [
    ("scroll up",     CommandAction.SCROLL_UP,    {}),
    ("scroll down",   CommandAction.SCROLL_DOWN,  {}),
    ("scroll left",   CommandAction.SCROLL_LEFT,  {}),
    ("scroll right",  CommandAction.SCROLL_RIGHT, {}),
    ("go up",         CommandAction.SCROLL_UP,    {}),
    ("go down",       CommandAction.SCROLL_DOWN,  {}),
    ("close window",  CommandAction.CLOSE_WINDOW, {}),
    ("close tab",     CommandAction.CLOSE_WINDOW, {"target": "tab"}),
    ("close",         CommandAction.CLOSE_WINDOW, {}),
    ("minimize",      CommandAction.MINIMIZE,     {}),
    ("maximize",      CommandAction.MAXIMIZE,     {}),
    ("next tab",      CommandAction.SWITCH_TAB,   {"direction": "next"}),
    ("previous tab",  CommandAction.SWITCH_TAB,   {"direction": "prev"}),
    ("new tab",       CommandAction.NEW_TAB,       {}),
    ("screenshot",    CommandAction.SCREENSHOT,   {}),
    ("take screenshot", CommandAction.SCREENSHOT, {}),
    ("undo",          CommandAction.UNDO,         {}),
    ("redo",          CommandAction.REDO,         {}),
    ("copy",          CommandAction.COPY,         {}),
    ("paste",         CommandAction.PASTE,        {}),
    ("cut",           CommandAction.CUT,          {}),
    ("select all",    CommandAction.SELECT_ALL,   {}),
    ("volume up",     CommandAction.VOLUME_UP,    {}),
    ("volume down",   CommandAction.VOLUME_DOWN,  {}),
    ("mute",          CommandAction.MUTE,         {}),
    ("play",          CommandAction.PLAY_PAUSE,   {}),
    ("pause",         CommandAction.PLAY_PAUSE,   {}),
    ("play pause",    CommandAction.PLAY_PAUSE,   {}),
    ("send it",       CommandAction.SEND,         {}),
    ("send",          CommandAction.SEND,         {}),
    ("delete that",   CommandAction.DELETE,       {}),
    ("delete",        CommandAction.DELETE,       {}),
]

# Sort longest-first so more specific phrases match before substrings
_GRAMMAR.sort(key=lambda x: len(x[0]), reverse=True)

_OPEN_APP_RE = re.compile(r"\b(?:open|launch)\s+([a-z0-9._-]+(?:\s+[a-z0-9._-]+){0,2})")


def _match_grammar(
    text: str,
    grammar: Optional[List[tuple[str, CommandAction, dict]]] = None,
) -> CommandIntent:
    """Match normalised text against the command grammar."""
    normalised = text.lower().strip().rstrip(".")
    active_grammar = grammar if grammar is not None else _GRAMMAR
    for phrase, action, args in active_grammar:
        if phrase in normalised:
            return CommandIntent(
                action=action,
                raw_text=text,
                confidence=0.90,
                args=dict(args),
            )
    open_match = _OPEN_APP_RE.search(normalised)
    if open_match:
        return CommandIntent(
            action=CommandAction.OPEN_APP,
            raw_text=text,
            confidence=0.90,
            args={"app": open_match.group(1)},
        )
    return CommandIntent(
        action=CommandAction.UNKNOWN,
        raw_text=text,
        confidence=0.0,
    )


def build_grammar_from_config(
    entries: List[Dict[str, Any]],
) -> List[tuple[str, CommandAction, dict]]:
    """Build sorted grammar tuples from YAML config entries."""
    parsed: List[tuple[str, CommandAction, dict]] = []
    for item in entries:
        phrase = str(item.get("phrase", "")).strip().lower()
        action_str = str(item.get("action", "unknown")).strip().lower()
        args = dict(item.get("args") or {})
        if not phrase:
            continue
        try:
            action = CommandAction(action_str)
        except ValueError:
            logger.warning("Unknown command action '%s' in config grammar; skipping.", action_str)
            continue
        parsed.append((phrase, action, args))
    parsed.sort(key=lambda x: len(x[0]), reverse=True)
    return parsed


# ---------------------------------------------------------------------------
# Vosk model management
# ---------------------------------------------------------------------------

MODEL_DIR = Path(__file__).parent.parent / "models" / "vosk-model-small-en-us-0.15"
MODEL_URL = (
    "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
)


def download_vosk_model(dest_dir: Path = MODEL_DIR) -> Path:
    """Download and unzip the Vosk small English model if not already present."""
    if dest_dir.exists():
        return dest_dir
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir.parent / "vosk-model-small-en-us-0.15.zip"
    logger.info("Downloading Vosk model from %s ...", MODEL_URL)
    urllib.request.urlretrieve(MODEL_URL, zip_path)
    logger.info("Extracting Vosk model...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir.parent)
    zip_path.unlink(missing_ok=True)
    logger.info("Vosk model ready at %s", dest_dir)
    return dest_dir


# ---------------------------------------------------------------------------
# Intent Parser
# ---------------------------------------------------------------------------

class VoskIntentParser:
    """Converts SpeechSegments → CommandIntent via Vosk offline ASR.

    If the Vosk model is not found, falls back to grammar-only matching
    on a placeholder transcript for testability.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        min_confidence: float = 0.60,
        custom_grammar: Optional[List[Dict[str, Any]]] = None,
        extra_phrases: Optional[List[str]] = None,
    ) -> None:
        self._model_path = self._resolve_model_path(model_path or MODEL_DIR)
        self.min_confidence = min_confidence
        self._grammar = (
            build_grammar_from_config(custom_grammar)
            if custom_grammar
            else _GRAMMAR
        )
        self._extra_phrases = list(extra_phrases or [])
        self._grammar_json = self._build_vosk_grammar_json()
        self._model: Optional[object] = None
        self._recogniser: Optional[object] = None
        self._vosk_ready = False
        self._load_model()

    def _build_vosk_grammar_json(self) -> str:
        """Build JSON phrase list so Vosk constrains decoding to valid commands & triggers."""
        default_triggers = [
            "command mode", "hey mouse", "type mode", "dictation mode",
            "dictation", "start typing", "stop listening", "sleep", "pause mouse", "idle",
            "yes", "confirm", "do it", "proceed", "ok", "yeah", "yep",
            "no", "cancel", "stop", "abort", "nope", "never mind",
            "open chrome", "open edge", "open notepad", "open code",
            "open explorer", "open calculator", "open terminal", "open spotify",
            "launch chrome", "launch notepad", "launch code",
        ]
        phrases = {phrase for phrase, _, _ in self._grammar}
        phrases.update(p.strip().lower() for p in default_triggers if p.strip())
        phrases.update(p.strip().lower() for p in self._extra_phrases if str(p).strip())
        phrases.add("[unk]")
        return json.dumps(sorted(phrases))

    @staticmethod
    def _resolve_model_path(preferred: Path) -> Path:
        try:
            if preferred.exists():
                return preferred
        except OSError:
            pass
        appdata = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
        alt = appdata / "VirtualMouse" / "models" / preferred.name
        try:
            return alt if alt.exists() else preferred
        except OSError:
            return preferred

    def _load_model(self) -> None:
        if not _VOSK_AVAILABLE:
            logger.warning("Vosk package not installed; voice command ASR disabled.")
            return
        if not self._model_path.exists():
            logger.warning(
                "Vosk model not found at %s; voice commands degraded (run scripts/first_run.py).",
                self._model_path,
            )
            return
        try:
            self._model = VoskModel(str(self._model_path))
            self._vosk_ready = True
            logger.info("Loaded Vosk model from %s.", self._model_path)
        except Exception as exc:
            logger.error("Failed to load Vosk model (%s): %s", self._model_path, exc)
            self._vosk_ready = False

    def _get_recogniser(self, sample_rate: int) -> object:
        """Return (or rebuild) a KaldiRecogniser for the given sample rate."""
        if (
            self._recogniser is None
            or getattr(self._recogniser, "_sr", None) != sample_rate
        ):
            grammar_json = getattr(self, "_grammar_json", None)
            try:
                if grammar_json:
                    self._recogniser = KaldiRecognizer(self._model, float(sample_rate), grammar_json)
                else:
                    self._recogniser = KaldiRecognizer(self._model, float(sample_rate))
            except TypeError:
                self._recogniser = KaldiRecognizer(self._model, float(sample_rate))
            self._recogniser._sr = sample_rate
        return self._recogniser

    def transcribe(self, segment: SpeechSegment) -> str:
        """Return the raw ASR transcript for a speech segment."""
        if not self._vosk_ready:
            return ""
        try:
            rec = self._get_recogniser(segment.sample_rate)
            samples = normalize_speech_samples(segment.samples)
            pcm_int16 = (samples * 32767).clip(-32768, 32767).astype(np.int16)
            rec.AcceptWaveform(pcm_int16.tobytes())
            result = json.loads(rec.FinalResult())
            raw = result.get("text", "")
            return " ".join(tok for tok in raw.split() if tok != "[unk]").strip()
        except Exception as exc:
            logger.warning("Vosk transcription error: %s", exc)
            return ""

    def parse(self, segment: SpeechSegment) -> CommandIntent:
        """Full pipeline: transcribe → grammar match → CommandIntent."""
        text = self.transcribe(segment)
        intent = _match_grammar(text, self._grammar)
        if intent.action != CommandAction.UNKNOWN and intent.confidence < self.min_confidence:
            logger.debug(
                "Suppressed low-confidence voice command '%s' (%.2f < %.2f).",
                intent.raw_text,
                intent.confidence,
                self.min_confidence,
            )
            return CommandIntent(
                action=CommandAction.UNKNOWN,
                raw_text=text,
                confidence=intent.confidence,
            )
        return intent

    def parse_text(self, text: str) -> CommandIntent:
        """Grammar-match only (useful for testing without a mic or model)."""
        return _match_grammar(text, getattr(self, "_grammar", _GRAMMAR))

    @property
    def is_ready(self) -> bool:
        return self._vosk_ready
