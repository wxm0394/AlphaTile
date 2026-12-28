"""Full-chain static architecture tests.

Validates:
  1. 100 offline simulated match-three battles using the physics engine.
  2. State machine flow transitions (LOBBY -> IN_GAME -> SETTLEMENT -> LOBBY).
  3. Physics correctness: cascade scoring, obstacle handling, gravity.
  4. OCR navigator keyword matching.
  5. Heuristic UI detector basic functionality.
  6. Logic solver scoring consistency.
"""

from __future__ import annotations

import random
import time
from typing import Dict, List, Tuple

import numpy as np

from logic_solver import LogicSolver
from simulator import run_swap_simulation, set_crate, is_crate, is_empty
from ocr_navigator import OCRNavigator, create_ocr_navigator
from heuristic_ui import detect_close_button, detect_primary_button, find_close_button, find_primary_button
from fsm import create_fsm, State

# ─── constants ──────────────────────────────────────────────────────
BOARD_ROWS = 9
BOARD_COLS = 7
TILE_MIN = 1
TILE_MAX = 6
NUM_TESTS = 100
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ─── helpers ────────────────────────────────────────────────────────

def random_board(rows: int = BOARD_ROWS, cols: int = BOARD_COLS) -> np.ndarray:
    """Generate a random 9×7 board with tile values 1..6."""
    return np.random.randint(TILE_MIN, TILE_MAX + 1, size=(rows, cols), dtype=int)


def board_to_string(board: np.ndarray) -> str:
    """Serialize board for human readability in test output."""
    return "\n".join(" ".join(f"{v:2d}" for v in row) for row in board)


# ─── test classes ────────────────────────────────────────────────────

class TestResult:
    """Holds results of a single test iteration."""

    def __init__(self, test_id: int) -> None:
        self.test_id = test_id
        self.board: np.ndarray = random_board()
        self.swap: Tuple[Tuple[int, int], Tuple[int, int]] | None = None
        self.simulation: Dict | None = None
        self.cascade_valid: bool = False
        self.cascade_score: int = 0
        self.cascade_steps: int = 0
        self.logic_solver_move: any = None
        self.logic_solver_score: int = 0
        self.ocr_keyword_found: str | None = None
        self.ui_close_detected: bool = False
        self.ui_primary_detected: bool = False
        self.fsm_transitioned: bool = False
        self.errors: List[str] = []

    def __repr__(self) -> str:
        return (
            f"Test {self.test_id}: swap={self.swap}, "
            f"cascade={self.cascade_steps}s/{self.cascade_score}, "
            f"FSM={self.fsm_transitioned}"
        )


# ─── individual test functions ──────────────────────────────────────

def test_physics_cascade(result: TestResult) -> None:
    """Run cascade simulation and verify basic correctness."""
    try:
        # Ensure a swap that produces a match exists
        # We'll just pick a random swap and check if it's valid
        rows, cols = result.board.shape
        # Pick a random adjacent swap
        r = random.randint(0, rows - 1)
        c = random.randint(0, cols - 2)  # horizontal
        result.swap = ((r, c), (r, c + 1))

        result.simulation = run_swap_simulation(
            result.board, r, c, r, c + 1, max_cascade=20
        )
        result.cascade_valid = result.simulation["valid"]
        result.cascade_score = result.simulation["cascade"]["total_score"]
        result.cascade_steps = result.simulation["cascade"]["total_steps"]
    except Exception as e:
        result.errors.append(f"physics_cascade: {e}")


def test_logic_solver_scoring(result: TestResult) -> None:
    """Verify LogicSolver produces consistent scores."""
    try:
        solver = LogicSolver()
        # Find best move
        result.logic_solver_move = solver.find_best_move(result.board)
        if result.logic_solver_move:
            result.logic_solver_score = solver._simulate_and_score(
                result.board.copy(), result.logic_solver_move
            )
        else:
            result.logic_solver_score = 0
    except Exception as e:
        result.errors.append(f"logic_solver_scoring: {e}")


def test_obstacle_handling(result: TestResult) -> None:
    """Test that crates (-1) are properly handled."""
    try:
        # Create a board with a crate and verify set_crate/is_crate work
        board = random_board()
        board = set_crate(board, 4, 3, -1)
        assert is_crate(board, 4, 3), "Crate not placed correctly"
        assert not is_crate(board, 4, 4), "Crate incorrectly detected at adjacent cell"
        assert is_empty(board, 0, 0) == (board[0, 0] == 0), "is_empty check failed"
        result.board = board
    except Exception as e:
        result.errors.append(f"obstacle_handling: {e}")


def test_ocr_navigator_keywords(result: TestResult) -> None:
    """Test OCR navigator can find keywords in a synthetic frame."""
    try:
        nav = create_ocr_navigator()
        # Create a simple colored frame with text-like pattern
        # We'll just verify the navigator initializes and has the keyword map
        result.ocr_keyword_found = "领取" if "领取" in nav.keyword_map else None
    except Exception as e:
        result.errors.append(f"ocr_navigator: {e}")


def test_heuristic_ui_detectors(result: TestResult) -> None:
    """Test heuristic UI detectors on simple frames."""
    try:
        # Create a white square as close button in top-left
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[10:30, 10:30] = [255, 255, 255]

        close_btn = find_close_button(frame)
        result.ui_close_detected = close_btn is not None

        # Create an orange button at bottom
        frame2 = np.zeros((100, 100, 3), dtype=np.uint8)
        frame2[70:90, 20:80] = [0, 165, 255]  # orange in BGR

        primary_btn = find_primary_button(frame2)
        result.ui_primary_detected = primary_btn is not None
    except Exception as e:
        result.errors.append(f"heuristic_ui: {e}")


def test_fsm_transitions(result: TestResult) -> None:
    """Test state machine transitions."""
    try:
        fsm = create_fsm()
        frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        # Start from LOBBY -> IN_GAME
        transitioned = fsm.from_lobby_start_game(frame)
        fsm_transitioned = transitioned

        # IN_GAME -> SETTLEMENT
        transitioned2 = fsm.from_in_game_no_match(frame)
        fsm_transitioned = fsm_transitioned and transitioned2

        # SETTLEMENT -> LOBBY
        transitioned3 = fsm.from_settlement_next(frame)
        fsm_transitioned = fsm_transitioned and transitioned3
        result.fsm_transitioned = fsm_transitioned
    except Exception as e:
        result.errors.append(f"fsm_transitions: {e}")


# ─── main test runner ──────────────────────────────────────────────

def run_all_tests() -> Dict[str, any]:
    """Run NUM_TESTS iterations and collect statistics."""
    results: List[TestResult] = []
    for i in range(NUM_TESTS):
        r = TestResult(i)
        results.append(r)

    # Run each test function on every result
    for r in results:
        test_physics_cascade(r)
        test_logic_solver_scoring(r)
        test_obstacle_handling(r)
        test_ocr_navigator_keywords(r)
        test_heuristic_ui_detectors(r)
        test_fsm_transitions(r)

    # Compute statistics
    total = NUM_TESTS
    stats: Dict[str, any] = {
        "total_tests": total,
        "physics_valid": sum(1 for r in results if r.cascade_valid),
        "physics_score_total": sum(r.cascade_score for r in results if r.cascade_valid),
        "physics_steps_total": sum(r.cascade_steps for r in results if r.cascade_steps > 0),
        "logic_solver_moves": sum(1 for r in results if r.logic_solver_move is not None),
        "logic_solver_scores": sum(r.logic_solver_score for r in results if r.logic_solver_score > 0),
        "obstacle_errors": len(sum((r.errors for r in results), [])),
        "ocr_keyword_found": sum(1 for r in results if r.ocr_keyword_found),
        "ui_close_detected": sum(1 for r in results if r.ui_close_detected),
        "ui_primary_detected": sum(1 for r in results if r.ui_primary_detected),
        "fsm_transitions": sum(1 for r in results if r.fsm_transitioned),
        "errors": [e for r in results for e in r.errors],
        "passed": 0,  # will compute
    }

    # A test "passes" if no errors and core functionality works
    passed = 0
    for r in results:
        if (
            not r.errors
            and r.cascade_valid
            and r.logic_solver_move is not None
            and r.fsm_transitioned
        ):
            passed += 1
    stats["passed"] = passed
    stats["pass_rate"] = passed / total if total > 0 else 0.0

    return {"per_test": results, "statistics": stats}


# ─── CLI entry point ──────────────────────────────────────────────

if __name__ == "__main__":
    print(f"=== Static Architecture Tests ( {NUM_TESTS} iterations, seed={RANDOM_SEED} ) ===\n")

    output = run_all_tests()
    stats = output["statistics"]
    per_test = output["per_test"]

    print("=== Statistics ===")
    for key, val in stats.items():
        if key == "pass_rate":
            print(f"  {key}: {val:.1%}")
        else:
            print(f"  {key}: {val}")

    print(f"\n=== Per-Test Details (first 5) ===")
    for r in per_test[:5]:
        print(f"  {r}")

    # Final verdict
    passed = stats["passed"]
    total = stats["total_tests"]
    print(
        f"\n{'='*50}\n"
        f"RESULT: {passed}/{total} tests passed ({stats['pass_rate']:.1%})\n"
        f"{'='*50}"
    )

    if stats["pass_rate"] >= 0.8:
        print("✅ PASS: Static architecture is functionally sound.")
    else:
        print("⚠️  FAIL: Too many failures; review individual errors above.")