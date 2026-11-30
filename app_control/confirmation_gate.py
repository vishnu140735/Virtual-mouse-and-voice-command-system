"""M12: Confirmation Gate for Destructive Actions.

Wraps the OSActionExecutor with a two-stage confirmation protocol for
actions flagged as destructive in the active AppProfile (e.g., close_window,
delete). A pending action is held for a configurable window; if the user
confirms within that window (via a second gesture click or voice "yes /
confirm"), the action executes; otherwise it is discarded.

Confirmation methods
--------------------
1. Voice: say "yes", "confirm", "do it", "proceed"
2. Gesture: a second left-click within the confirmation window
3. Timeout: auto-cancel after `confirm_timeout_sec`

Cancel methods
--------------
1. Voice: say "no", "cancel", "stop", "abort"
2. Any other gesture or command (non-confirming action received)
"""

from __future__ import annotations

import re
import time
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable, Optional

from app_control.app_profiles import AppProfileRegistry
from app_control.executor import OSActionExecutor
from fusion.engine import FusedIntent, IntentType
from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Confirmation state
# ---------------------------------------------------------------------------

class GateState(str, Enum):
    IDLE       = "idle"       # no pending action
    PENDING    = "pending"    # waiting for confirmation
    CONFIRMED  = "confirmed"  # action executed
    CANCELLED  = "cancelled"  # action discarded


_CONFIRM_PHRASES = {"yes", "confirm", "do it", "proceed", "ok", "yeah", "yep"}
_CANCEL_PHRASES  = {"no", "cancel", "stop", "abort", "nope", "never mind"}

# Actions that always require confirmation (supplemented by per-profile list)
_ALWAYS_CONFIRM: frozenset[IntentType] = frozenset({
    IntentType.CLOSE_WINDOW,
    IntentType.SEND,
    IntentType.DELETE,
})


@dataclass
class PendingAction:
    """An action held for confirmation."""
    intent: FusedIntent
    received_at: float
    timeout_sec: float

    @property
    def is_expired(self) -> bool:
        return time.monotonic() - self.received_at > self.timeout_sec


# ---------------------------------------------------------------------------
# Confirmation Gate
# ---------------------------------------------------------------------------

class ConfirmationGate:
    """Wraps an OSActionExecutor and intercepts destructive intents.

    Args:
        executor: The underlying OS action executor.
        registry: App profile registry (to check per-app requires_confirm).
        confirm_timeout_sec: Seconds to wait for confirmation before auto-cancel.
        on_state_change: Optional callback(state, pending_intent) for UI feedback.
    """

    def __init__(
        self,
        executor: Optional[OSActionExecutor] = None,
        registry: Optional[AppProfileRegistry] = None,
        confirm_timeout_sec: float = 4.0,
        on_state_change: Optional[Callable[[GateState, Optional[FusedIntent]], None]] = None,
        always_confirm: Optional[Iterable[str]] = None,
        confirm_phrases: Optional[Iterable[str]] = None,
        cancel_phrases: Optional[Iterable[str]] = None,
    ) -> None:
        self.registry = registry or AppProfileRegistry()
        self.executor = executor or OSActionExecutor(registry=self.registry)
        self.confirm_timeout_sec = confirm_timeout_sec
        self.on_state_change = on_state_change
        self.always_confirm: frozenset[str] = frozenset(
            a.value for a in _ALWAYS_CONFIRM
        ) | (
            {str(x).strip().lower() for x in always_confirm if str(x).strip()}
            if always_confirm is not None
            else frozenset()
        )
        self.confirm_phrases = (
            {("yes" if p is True else ("no" if p is False else str(p).lower())) for p in confirm_phrases}
            if confirm_phrases
            else _CONFIRM_PHRASES
        )
        self.cancel_phrases = (
            {("yes" if p is True else ("no" if p is False else str(p).lower())) for p in cancel_phrases}
            if cancel_phrases
            else _CANCEL_PHRASES
        )

        self._lock = threading.Lock()
        self._pending: Optional[PendingAction] = None
        self._state: GateState = GateState.IDLE

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def state(self) -> GateState:
        return self._state

    @property
    def pending_intent(self) -> Optional[FusedIntent]:
        return self._pending.intent if self._pending else None

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def handle(self, intent: FusedIntent) -> GateState:
        """Submit an intent through the confirmation gate.

        Returns the resulting GateState so the caller can update the UI.
        """
        if intent is None or not isinstance(getattr(intent, "intent_type", None), IntentType):
            logger.warning("Blocked malformed intent in ConfirmationGate: %r", intent)
            return self._state

        with self._lock:
            # Expire stale pending action before anything else
            if self._pending and self._pending.is_expired:
                self._cancel("timeout")

            # --- We are waiting for confirmation ---
            if self._state == GateState.PENDING:
                return self._handle_while_pending(intent)

            # --- Normal idle flow ---
            if self._needs_confirmation(intent):
                return self._arm(intent)

            # Safe action — execute immediately
            self.executor.execute(intent)
            return GateState.IDLE

    def confirm(self) -> GateState:
        """Programmatically confirm the pending action (e.g., from voice 'yes')."""
        with self._lock:
            if self._state == GateState.PENDING and self._pending:
                if not self._pending.is_expired:
                    self.executor.execute(self._pending.intent)
                    self._pending = None
                    self._state = GateState.CONFIRMED
                    self._notify(GateState.CONFIRMED, None)
                    return GateState.CONFIRMED
                else:
                    self._cancel("expired")
            return self._state

    def cancel(self) -> GateState:
        """Programmatically cancel the pending action."""
        with self._lock:
            self._cancel("explicit")
            return self._state

    # ------------------------------------------------------------------
    # Voice transcript hook
    # ------------------------------------------------------------------

    def process_voice_input(self, transcript: str) -> bool:
        """Check a voice transcript for confirm/cancel phrases.

        Returns True if the transcript was consumed as a gate response.
        Cancel phrases take priority over confirm phrases (fail-safe).
        """
        if self._state != GateState.PENDING or not isinstance(transcript, str):
            return False
        normalised = transcript.lower().strip().rstrip(".")
        if not normalised:
            return False
        if any(re.search(rf"\b{re.escape(p)}\b", normalised) for p in self.cancel_phrases):
            self.cancel()
            return True
        if any(re.search(rf"\b{re.escape(p)}\b", normalised) for p in self.confirm_phrases):
            self.confirm()
            return True
        return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _needs_confirmation(self, intent: FusedIntent) -> bool:
        """Return True if this intent requires confirmation."""
        action_name = str(getattr(intent.intent_type, "value", intent.intent_type)).strip().lower()
        arg_action = str((intent.command_args or {}).get("action", "")).strip().lower()
        if action_name in self.always_confirm or arg_action in self.always_confirm:
            return True
        profile = self.registry.get_active_profile()
        return action_name in profile.requires_confirm or arg_action in profile.requires_confirm

    def _arm(self, intent: FusedIntent) -> GateState:
        """Hold the intent pending confirmation."""
        self._pending = PendingAction(
            intent=intent,
            received_at=time.monotonic(),
            timeout_sec=self.confirm_timeout_sec,
        )
        self._state = GateState.PENDING
        logger.info("Confirmation gate armed for '%s'.", intent.intent_type.value)
        self._notify(GateState.PENDING, intent)
        return GateState.PENDING

    def _handle_while_pending(self, intent: FusedIntent) -> GateState:
        """Decide what to do with a new intent when already in PENDING state."""
        # A LEFT_CLICK while pending acts as confirmation
        if intent.intent_type == IntentType.LEFT_CLICK:
            return self._confirm_locked()
        # Any other non-NONE, non-cursor intent cancels the pending action
        if intent.intent_type not in (IntentType.NONE, IntentType.CURSOR_MOVE,
                                      IntentType.DRAG_MOVE):
            self._cancel("superseded")
            # If the new intent itself needs confirmation, re-arm
            if self._needs_confirmation(intent):
                return self._arm(intent)
            self.executor.execute(intent)
        return self._state

    def _confirm_locked(self) -> GateState:
        """Execute the pending action (called with _lock held)."""
        if self._pending and not self._pending.is_expired:
            self.executor.execute(self._pending.intent)
            self._pending = None
            self._state = GateState.CONFIRMED
            self._notify(GateState.CONFIRMED, None)
        else:
            self._cancel("expired")
        return self._state

    def _cancel(self, reason: str = "explicit") -> None:
        self._pending = None
        self._state = GateState.IDLE
        self._notify(GateState.IDLE, None)

    def _notify(self, state: GateState, intent: Optional[FusedIntent]) -> None:
        if self.on_state_change:
            self.on_state_change(state, intent)
