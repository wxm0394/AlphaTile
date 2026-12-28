"""Phase 5 hierarchical finite state machine (FSM) for AlphaTile.

Coordinates:
- FrameStabilizer (animation settling gate)
- System 1 fast loop (VisionEngine + LogicSolver + banned-move memory)
- Phase 5 UI dispatch funnel (L1 template -> L2 RapidOCR -> L3 VLM fallback)
- SafetyGuard (purchase/payment protection + bounds & confidence checks)
- Circuit breaker (back-key recovery -> PAUSED escalation on persistent stuck UI)
"""

from __future__ import annotations

import random
import time
from collections import deque
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from frame_stabilizer import FrameStabilizer
from logic_solver import LogicSolver, Move
from safety_guard import SafetyGuard, UiAction
from ui_detector import UiDetector
from vlm_fallback import VlmFallbackClient


class BotState(str, Enum):
    OBSERVE = "OBSERVE"
    WAIT_SETTLE = "WAIT_SETTLE"
    IN_GAME_SOLVE = "IN_GAME_SOLVE"
    EXECUTE_SWIPE = "EXECUTE_SWIPE"
    UI_DISPATCH = "UI_DISPATCH"
    STALEMATE_RECOVERY = "STALEMATE_RECOVERY"
    PAUSED = "PAUSED"


class GameStateMachine:
    """Explicit FSM driving board play, settling, popup handling, and safety recovery."""

    def __init__(
        self,
        *,
        config: dict[str, Any],
        controller: Any,
        vision: Any,
        solver: LogicSolver,
        stabilizer: FrameStabilizer | None = None,
        ui_detector: UiDetector | None = None,
        vlm_client: VlmFallbackClient | None = None,
        safety_guard: SafetyGuard | None = None,
    ) -> None:
        self.config = config
        self.controller = controller
        self.vision = vision
        self.solver = solver

        stab_cfg = config["stabilizer"]
        self.stabilizer = (
            stabilizer
            if stabilizer is not None
            else FrameStabilizer(
                enabled=stab_cfg["enabled"],
                mad_threshold=stab_cfg["mad_threshold"],
                required_stable_frames=stab_cfg["required_stable_frames"],
                max_settle_sec=stab_cfg["max_settle_sec"],
            )
        )

        safety_cfg = config["safety"]
        self.safety_guard = (
            safety_guard
            if safety_guard is not None
            else SafetyGuard(
                blocked_keywords=safety_cfg["blocked_keywords"],
                safe_dismiss_keywords=safety_cfg["safe_dismiss_keywords"],
                min_vlm_confidence=safety_cfg["min_vlm_confidence"],
            )
        )

        ui_cfg = config["ui"]
        self.ui_detector = (
            ui_detector
            if ui_detector is not None
            else UiDetector(
                button_templates=config["templates"].get("buttons", {}),
                ui_template_dir=ui_cfg["template_dir"],
                template_threshold=ui_cfg["template_threshold"],
                template_scales=ui_cfg["template_scales"],
                button_priority=ui_cfg["button_priority"],
                ocr_enabled=ui_cfg["ocr_enabled"],
                ocr_keywords=ui_cfg["ocr_keywords"],
                ocr_min_score=ui_cfg["ocr_min_score"],
                safety_guard=self.safety_guard,
            )
        )

        vlm_cfg = config["vlm"]
        self.vlm_client = (
            vlm_client
            if vlm_client is not None
            else VlmFallbackClient(
                enabled=vlm_cfg["enabled"],
                base_url=vlm_cfg["base_url"],
                model=vlm_cfg["model"],
                api_key=vlm_cfg["api_key"],
                api_key_env=vlm_cfg["api_key_env"],
                timeout_sec=vlm_cfg["timeout_sec"],
                cooldown_sec=vlm_cfg["cooldown_sec"],
                max_calls_per_hour=vlm_cfg["max_calls_per_hour"],
                max_image_side=vlm_cfg["max_image_side"],
                jpeg_quality=vlm_cfg["jpeg_quality"],
            )
        )

        timing = config["timing"]
        self.swipe_duration_range = timing["swipe_duration_range_ms"]
        self.coordinate_jitter = timing["coordinate_jitter_px"]
        self.post_swipe_wait = timing["post_swipe_wait_sec"]
        self.dead_board_wait = timing["dead_board_wait_sec"]
        self.invalid_board_wait = timing["invalid_board_wait_sec"]
        self.min_valid_ratio = timing["min_valid_tile_ratio"]

        fsm_cfg = config["fsm"]
        self.vlm_trigger_invalid_frames = int(fsm_cfg["vlm_trigger_invalid_frames"])
        self.max_ui_retries = int(fsm_cfg["max_ui_retries"])
        self.pause_on_escalation = bool(fsm_cfg["pause_on_escalation"])

        self.debug_enabled = config["debug"]["enabled"]
        self.debug_dir = Path(config["debug"]["save_dir"])
        if self.debug_enabled:
            self.debug_dir.mkdir(parents=True, exist_ok=True)

        self.state: BotState = BotState.OBSERVE
        self.banned_moves: set[Move] = set()
        self.last_matrix_hash: str | None = None
        self.last_move: Move | None = None
        self.invalid_streak: int = 0
        self.ui_retry_count: int = 0
        self.recent_actions: deque[str] = deque(maxlen=5)

        self.stats: dict[str, Any] = {
            "total_frames": 0,
            "settled_wait_frames": 0,
            "valid_frames": 0,
            "invalid_frames": 0,
            "dead_frames": 0,
            "moves_executed": 0,
            "ui_actions_executed": 0,
            "ui_tree_hits": 0,
            "vlm_calls": 0,
            "safety_blocks": 0,
            "start_time": 0.0,
        }

    def _save_debug(self, frame: np.ndarray, matrix: list[list[int]], filename: str) -> None:
        if not self.debug_enabled:
            return
        self.vision.save_debug_image(frame, matrix, self.debug_dir / filename)

    @staticmethod
    def _get_valid_tile_ratio(matrix: list[list[int]]) -> float:
        if not matrix or not matrix[0]:
            return 0.0
        total = len(matrix) * len(matrix[0])
        valid = sum(1 for row in matrix for cell in row if cell != 0)
        return valid / total

    def _apply_jitter(self, x: int, y: int) -> tuple[int, int]:
        jitter = self.coordinate_jitter
        if jitter <= 0:
            return x, y
        return x + random.randint(-jitter, jitter), y + random.randint(-jitter, jitter)

    def _execute_swipe(self, move: Move, now: float | None = None) -> None:
        self.state = BotState.EXECUTE_SWIPE
        (r1, c1), (r2, c2) = move

        x1, y1 = self._apply_jitter(*self.vision.grid_to_screen(r1, c1))
        x2, y2 = self._apply_jitter(*self.vision.grid_to_screen(r2, c2))
        duration = random.randint(self.swipe_duration_range[0], self.swipe_duration_range[1])

        self.controller.swipe(x1, y1, x2, y2, duration)
        self.stats["moves_executed"] += 1
        self.recent_actions.append(f"swipe:{move}")
        print(
            f"[Action] Swipe ({x1}, {y1}) -> ({x2}, {y2}), "
            f"duration={duration}ms"
        )

        # Arm settling gate so subsequent frames wait for cascade animations to finish
        self.stabilizer.arm(now=now)
        if not self.stabilizer.enabled:
            wait_time = random.uniform(self.post_swipe_wait[0], self.post_swipe_wait[1])
            if wait_time > 0:
                time.sleep(wait_time)

    def _detect_l0_ui_tree(self, frame: np.ndarray) -> UiAction | None:
        """L0 fast path: query Accessibility UI tree when controller supports get_ui_tree()."""
        if not hasattr(self.controller, "get_ui_tree"):
            return None
        try:
            nodes = self.controller.get_ui_tree()
        except Exception:
            return None
        return self.safety_guard.inspect_ui_tree(nodes, frame.shape)

    def _execute_ui_action(
        self,
        action: UiAction,
        frame: np.ndarray,
        now: float | None = None,
    ) -> bool:
        """Validate with SafetyGuard and execute a UI action. Returns True if executed."""
        allowed, reason = self.safety_guard.validate_action(action, frame.shape)
        if not allowed:
            self.stats["safety_blocks"] += 1
            print(f"[SafetyGuard] Blocked {action.source} action ({action.label}): {reason}")
            self.recent_actions.append(f"blocked:{action.source}:{action.label}")
            # Safe fallback when payment/purchase prompt is detected: press back
            if action.screen_type in self.safety_guard.blocked_screen_types:
                if hasattr(self.controller, "press_back"):
                    self.controller.press_back()
                    self.stats["ui_actions_executed"] += 1
                    self.stabilizer.arm(now=now)
                    return True
            return False

        if action.action == "tap" and action.point is not None:
            tx, ty = self._apply_jitter(action.point[0], action.point[1])
            tx = min(frame.shape[1] - 1, max(0, tx))
            ty = min(frame.shape[0] - 1, max(0, ty))
            self.controller.tap(tx, ty)
            self.stats["ui_actions_executed"] += 1
            if action.source == "ui_tree":
                self.stats["ui_tree_hits"] += 1
            self.recent_actions.append(f"tap:{action.source}:{action.label}@({tx},{ty})")
            print(f"[UI/{action.source}] Tap ({tx}, {ty}) label={action.label!r} ({action.reason})")
            self.stabilizer.arm(now=now)
            return True

        if action.action == "back":
            if action.screen_type in self.safety_guard.blocked_screen_types:
                self.stats["safety_blocks"] += 1
                print(f"[SafetyGuard] Intercepted {action.source} ({action.label}): {action.reason}")
            if hasattr(self.controller, "press_back"):
                self.controller.press_back()
                self.stats["ui_actions_executed"] += 1
                if action.source == "ui_tree":
                    self.stats["ui_tree_hits"] += 1
                self.recent_actions.append(f"back:{action.source}")
                print(f"[UI/{action.source}] Press BACK ({action.reason})")
                self.stabilizer.arm(now=now)
                return True
            return False

        if action.action == "pause":
            self.state = BotState.PAUSED
            print(f"[FSM] Escalated to PAUSED by {action.source}: {action.reason}")
            return False

        # action == "wait"
        print(f"[UI/{action.source}] Wait ({action.reason})")
        return False

    def _handle_invalid_board(
        self,
        frame: np.ndarray,
        matrix: list[list[int]],
        valid_ratio: float,
        now: float | None = None,
    ) -> BotState:
        self.state = BotState.UI_DISPATCH
        self.stats["invalid_frames"] += 1
        self.invalid_streak += 1

        # L0 Accessibility UI tree -> L1 Template -> L2 OCR
        ui_action = self._detect_l0_ui_tree(frame)
        if ui_action is None:
            ui_action = self.ui_detector.detect(frame)

        # L3 VLM fallback when L1/L2 miss and invalid streak crosses threshold
        if ui_action is None and self.invalid_streak >= self.vlm_trigger_invalid_frames:
            vlm_action = self.vlm_client.decide(
                frame,
                context_note=(
                    f"Board valid_ratio={valid_ratio:.1%} for {self.invalid_streak} frames; "
                    "L1 template and L2 OCR found no button."
                ),
                recent_actions=list(self.recent_actions),
                now=now,
            )
            if vlm_action is not None:
                self.stats["vlm_calls"] += 1
                ui_action = vlm_action

        if ui_action is not None:
            executed = self._execute_ui_action(ui_action, frame, now=now)
            if self.state == BotState.PAUSED:
                self._save_debug(frame, matrix, "paused_escalation.png")
                return self.state
            if executed:
                self.ui_retry_count += 1
                if self.ui_retry_count > self.max_ui_retries:
                    return self._escalate_stuck_ui(frame, matrix, now=now)
                return self.state

        if self.invalid_streak > self.max_ui_retries and self.ui_retry_count >= self.max_ui_retries:
            return self._escalate_stuck_ui(frame, matrix, now=now)

        print(f"[State] Invalid board ({valid_ratio:.1%} valid, streak={self.invalid_streak}), waiting...")
        if self.invalid_board_wait > 0:
            time.sleep(self.invalid_board_wait)
        return self.state

    def _escalate_stuck_ui(
        self,
        frame: np.ndarray,
        matrix: list[list[int]],
        now: float | None = None,
    ) -> BotState:
        self._save_debug(frame, matrix, "stuck_ui_escalation.png")
        if self.pause_on_escalation:
            self.state = BotState.PAUSED
            print(
                f"[FSM] UI stuck after {self.ui_retry_count} retries; "
                "pausing for manual review."
            )
            return self.state

        if hasattr(self.controller, "press_back"):
            self.controller.press_back()
            self.stats["ui_actions_executed"] += 1
            self.ui_retry_count = 0
            self.stabilizer.arm(now=now)
            print("[FSM] UI retry limit reached; pressed BACK and reset retry counter.")
        return self.state

    def step(self, frame: np.ndarray, now: float | None = None) -> BotState:
        """Process one video frame through the FSM and return the resulting state."""
        if self.state == BotState.PAUSED:
            return self.state

        self.stats["total_frames"] += 1
        board = self.vision.extract_board(frame)

        # Gate 1: wait for animation settling after previous swipe/tap
        settled, mad = self.stabilizer.update(board, now=now)
        if not settled:
            self.state = BotState.WAIT_SETTLE
            self.stats["settled_wait_frames"] += 1
            return self.state

        self.state = BotState.OBSERVE
        tiles = self.vision.split_grid(board)
        matrix = self.vision.predict_board(tiles)
        valid_ratio = self._get_valid_tile_ratio(matrix)

        # Gate 2: non-board screen (popup / settlement / lobby / ad)
        if valid_ratio < self.min_valid_ratio:
            return self._handle_invalid_board(frame, matrix, valid_ratio, now=now)

        # Valid in-game board recovered -> reset UI streak counters
        self.invalid_streak = 0
        self.ui_retry_count = 0
        self.stats["valid_frames"] += 1
        self.state = BotState.IN_GAME_SOLVE

        # Track whether last move changed the board
        matrix_hash = str(tuple(tuple(row) for row in matrix))
        if self.last_matrix_hash is not None:
            if matrix_hash == self.last_matrix_hash and self.last_move is not None:
                if self.last_move not in self.banned_moves:
                    self.banned_moves.add(self.last_move)
                    print(f"[Banned] Move {self.last_move} left the board unchanged; banning it")
                    self._save_debug(frame, matrix, "hallucination_check.png")
            elif matrix_hash != self.last_matrix_hash:
                if self.banned_moves:
                    print(
                        f"[State] Board changed; clearing {len(self.banned_moves)} banned move(s)"
                    )
                self.banned_moves.clear()
        self.last_matrix_hash = matrix_hash

        # Find best unbanned move
        move = self.solver.find_best_move(matrix, self.banned_moves)

        if move is None and self.banned_moves:
            self.state = BotState.STALEMATE_RECOVERY
            print(
                f"[Banned] All legal moves exhausted ({len(self.banned_moves)} banned); "
                "checking UI/VLM before clearing blacklist"
            )
            self._save_debug(frame, matrix, "hallucination_check.png")

            # Before blind random swap, check if an overlay/popup is blocking input
            overlay_action = self._detect_l0_ui_tree(frame)
            if overlay_action is None:
                overlay_action = self.ui_detector.detect(frame)
            if overlay_action is None:
                overlay_action = self.vlm_client.decide(
                    frame,
                    context_note="All legal swaps failed to change board; check for blocking popup.",
                    recent_actions=list(self.recent_actions),
                    now=now,
                )
                if overlay_action is not None:
                    self.stats["vlm_calls"] += 1

            if overlay_action is not None and overlay_action.action != "wait":
                self._execute_ui_action(overlay_action, frame, now=now)
                return self.state

            self.banned_moves.clear()
            rows = len(matrix)
            cols = len(matrix[0]) if rows else 0
            adjacent_moves = [
                ((r, c), (nr, nc))
                for r in range(rows)
                for c in range(cols)
                for nr, nc in ((r, c + 1), (r + 1, c))
                if nr < rows and nc < cols
            ]
            if adjacent_moves:
                move = random.choice(adjacent_moves)
                print(f"[Trying next] Random adjacent swap to break stalemate: {move}")
            else:
                if self.dead_board_wait > 0:
                    time.sleep(self.dead_board_wait)
                return self.state

        if move is None:
            self.stats["dead_frames"] += 1
            print("[State] No valid moves found (dead board), waiting...")
            if self.dead_board_wait > 0:
                time.sleep(self.dead_board_wait)
            return self.state

        self.last_move = move
        self._execute_swipe(move, now=now)
        return self.state
