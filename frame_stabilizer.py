"""Frame stability detector (settling gate) for match-three animations.

Replaces blind fixed sleeps with pixel-difference monitoring on the board ROI
so the bot resumes immediately after short cascades and waits patiently through
long combos without reading half-animated tiles.
"""

from __future__ import annotations

import time

import cv2
import numpy as np


class FrameStabilizer:
    """Detect when the board ROI has stopped animating."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        mad_threshold: float = 3.0,
        required_stable_frames: int = 2,
        max_settle_sec: float = 4.0,
    ) -> None:
        if mad_threshold < 0:
            raise ValueError("mad_threshold must be >= 0")
        if required_stable_frames < 0:
            raise ValueError("required_stable_frames must be >= 0")
        if max_settle_sec < 0:
            raise ValueError("max_settle_sec must be >= 0")

        self.enabled = enabled
        self.mad_threshold = float(mad_threshold)
        self.required_stable_frames = int(required_stable_frames)
        self.max_settle_sec = float(max_settle_sec)

        self._prev_roi: np.ndarray | None = None
        self._stable_count: int = 0
        self._waiting: bool = False
        self._wait_started_at: float | None = None

    @property
    def is_waiting(self) -> bool:
        return self._waiting

    def arm(self, now: float | None = None) -> None:
        """Arm the settling gate after an action (swipe/tap)."""
        self._prev_roi = None
        self._stable_count = 0
        if not self.enabled or self.required_stable_frames == 0:
            self._waiting = False
            self._wait_started_at = None
            return
        self._waiting = True
        self._wait_started_at = time.monotonic() if now is None else float(now)

    def reset(self) -> None:
        """Clear internal state without arming a wait."""
        self._prev_roi = None
        self._stable_count = 0
        self._waiting = False
        self._wait_started_at = None

    def update(
        self,
        board_roi: np.ndarray,
        now: float | None = None,
    ) -> tuple[bool, float]:
        """Feed the latest board ROI and return ``(is_settled, mad)``."""
        if not self.enabled or not self._waiting:
            return True, 0.0

        current_time = time.monotonic() if now is None else float(now)
        if self._wait_started_at is None:
            self._wait_started_at = current_time

        if self._prev_roi is None or self._prev_roi.shape != board_roi.shape:
            self._prev_roi = board_roi.copy()
            self._stable_count = 0
            if current_time - self._wait_started_at >= self.max_settle_sec:
                self._waiting = False
                return True, 0.0
            return False, float("inf")

        diff = cv2.absdiff(board_roi, self._prev_roi)
        mad = float(np.mean(diff))
        self._prev_roi = board_roi.copy()

        if mad <= self.mad_threshold:
            self._stable_count += 1
        else:
            self._stable_count = 0

        elapsed = current_time - self._wait_started_at
        if self._stable_count >= self.required_stable_frames or elapsed >= self.max_settle_sec:
            self._waiting = False
            return True, mad

        return False, mad
