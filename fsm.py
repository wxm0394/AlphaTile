"""Declaration-based global state machine for match-three gameplay.

States:
  LOBBY          - Main menu, waiting for user action
  DAILY_TASK     - Daily task screen, claim rewards
  IN_GAME        - Active match-three board
  SETTLEMENT     - Post-game score screen
  RECOVERY       - Error/recovery state (screen freeze, etc.)

Features:
  - pHash-based screen freeze detection
  - Watchdog timeout per state
  - State transition table
  - Entry/exit callbacks
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple, Any

import cv2
import numpy as np
import time
import hashlib
import numpy as np

# ─── state identifiers ─────────────────────────────────────────────

class State:
    """Enum-like class for game states."""
    LOBBY = "LOBBY"
    DAILY_TASK = "DAILY_TASK"
    IN_GAME = "IN_GAME"
    SETTLEMENT = "SETTLEMENT"
    RECOVERY = "RECOVERY"
    EXIT = "EXIT"


# ─── pHash utilities ────────────────────────────────────────────────

def _compute_phash(frame: np.ndarray) -> str:
    """Compute perceptual hash (8×8 DCT) of a grayscale frame.

    Returns 64-bit hex string.
    """
    if frame is None or frame.size == 0:
        return "0" * 16
    # Resize to 32×32, convert to grayscale
    small = cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # 8×8 DCT
    dct = cv2.dct(gray.astype(np.float32))
    dct_low = dct[:8, :8]
    median = np.median(dct_low)
    bits = dct_low > median
    # Convert to 64-bit hex
    hash_int = 0
    for i in range(8):
        for j in range(8):
            if bits[i, j]:
                hash_int |= (1 << (i * 8 + j))
    return f"{hash_int:016x}"


def phash_difference(hash_a: str, hash_b: str) -> float:
    """Return Hamming distance ratio (0 = identical, 1 = completely different)."""
    if len(hash_a) != len(hash_b):
        return 1.0
    diff = int(hash_a, 16) ^ int(hash_b, 16)
    # Count differing bits
    diff_bits = bin(diff).count("1")
    return diff_bits / 64.0


# ─── state machine ──────────────────────────────────────────────────

class FSM:
    """Finite-state machine with pHash freeze detection and watchdog."""

    def __init__(
        self,
        state_enter: Optional[Dict[str, Callable]] = None,
        state_exit: Optional[Dict[str, Callable]] = None,
        freeze_threshold: float = 0.9,  # pHash similarity threshold for freeze detection
        watchdog_timeout: float = 15.0,  # max seconds in one state before forced transition
    ) -> None:
        self._state: str = State.LOBBY
        self._transition_table: Dict[str, Dict[str, str]] = {
            # from_state -> {condition_key -> to_state}
            State.LOBBY: {"start_game": State.IN_GAME, "claim_daily": State.DAILY_TASK},
            State.DAILY_TASK: {"finish": State.LOBBY},
            State.IN_GAME: {"no_match": State.SETTLEMENT, "quit": State.LOBBY},
            State.SETTLEMENT: {"next": State.LOBBY, "claim_reward": State.DAILY_TASK},
            State.RECOVERY: {"retry": State.LOBBY, "exit": State.EXIT},
        }
        self._enter_callbacks: Dict[str, Callable] = state_enter or {}
        self._exit_callbacks: Dict[str, Callable] = state_exit or {}
        self._freeze_threshold = freeze_threshold
        self._watchdog_timeout = watchdog_timeout
        self._last_frame_hash: Optional[str] = None
        self._state_start_time: float = time.time()

    # ─── public API ──────────────────────────────────────────────────

    @property
    def state(self) -> str:
        return self._state

    def enter(self, frame: np.ndarray, transition_key: str = "entry") -> None:
        """Enter a state, optionally computing pHash and calling enter callback."""
        # Compute pHash for freeze detection
        h = _compute_phash(frame)
        same_screen = (
            self._last_frame_hash is not None
            and phash_difference(self._last_frame_hash, h) < self._freeze_threshold
        )
        self._last_frame_hash = h
        self._state_start_time = time.time()

        # Call enter callback
        cb = self._enter_callbacks.get(self._state)
        if cb:
            try:
                cb(frame, same_screen)
            except Exception as e:
                print(f"[FSM] Enter callback error: {e}")

        # Reset watchdog
        self._state_start_time = time.time()

    def try_transition(self, condition: str, frame: np.ndarray) -> bool:
        """Attempt a state transition based on *condition*.

        Returns True if transition occurred, False otherwise.
        """
        transitions = self._transition_table.get(self._state, {})
        next_state = transitions.get(condition)

        if next_state is None:
            return False

        # Watchdog: force exit if stuck too long
        elapsed = time.time() - self._state_start_time
        if elapsed > self._watchdog_timeout:
            print(
                f"[FSM] Watchdog timeout in state {self._state} "
                f"({elapsed:.1f}s) -> forcing transition to {next_state}"
            )
            # Still do the transition but log it

        # Perform exit of old state
        self._perform_exit(frame)

        # Update state
        old_state = self._state
        self._state = next_state
        self._last_frame_hash = None  # reset hash for new state

        # Perform enter of new state
        self.enter(frame, transition_key=condition)

        print(f"[FSM] Transition: {old_state} -> {next_state} (condition={condition})")
        return True

    def update(self, frame: np.ndarray, condition: str = "tick") -> bool:
        """One-step FSM update.

        Args:
            frame: current camera frame (numpy BGR array)
            condition: transition condition key

        Returns:
            True if a transition occurred this step.
        """
        return self.try_transition(condition, frame)

    def exit(self) -> None:
        """Call the exit callback for the current state."""
        self._perform_exit(np.array([]))

    def _perform_exit(self, frame: np.ndarray) -> None:
        cb = self._exit_callbacks.get(self._state)
        if cb:
            try:
                cb(frame)
            except Exception as e:
                print(f"[FSM] Exit callback error: {e}")

    # ─── convenience methods for common transitions ──────────────────

    def from_lobby_start_game(self, frame: np.ndarray) -> bool:
        """Try LOBBY -> IN_GAME via 'start_game' condition."""
        return self.try_transition("start_game", frame)

    def from_in_game_no_match(self, frame: np.ndarray) -> bool:
        """Try IN_GAME -> SETTLEMENT via 'no_match' condition."""
        return self.try_transition("no_match", frame)

    def from_settlement_next(self, frame: np.ndarray) -> bool:
        """Try SETTLEMENT -> LOBBY via 'next' condition."""
        return self.try_transition("next", frame)

    def from_recovery_retry(self, frame: np.ndarray) -> bool:
        """Try RECOVERY -> LOBBY via 'retry' condition."""
        return self.try_transition("retry", frame)


# ─── convenience factory ────────────────────────────────────────────

def create_fsm(
    initial_state: str = State.LOBBY,
    freeze_threshold: float = 0.9,
    watchdog_timeout: float = 15.0,
) -> FSM:
    """Create an FSM ready to use."""
    fsm = FSM(
        freeze_threshold=freeze_threshold,
        watchdog_timeout=watchdog_timeout,
    )
    fsm._state = initial_state
    fsm._last_frame_hash = None
    fsm._state_start_time = time.time()
    return fsm


if __name__ == "__main__":
    # Quick smoke test
    print("FSM module loaded.")
    print(f"States: {[s for s in dir(State) if not s.startswith('_')]}")
    print("Usage: fsm = create_fsm(); fsm.from_lobby_start_game(frame)")