"""Offline unit tests for 2-ply lookahead, gravity simulation, and natural cascade scoring."""

from __future__ import annotations

import time

import numpy as np
import pytest

from config_loader import normalize_config
from logic_solver import LogicSolver


# ---------------------------------------------------------------------------
# 1. Gravity simulation (normal + obstacle barrier)
# ---------------------------------------------------------------------------


def test_apply_gravity_compacts_movable_tiles_and_respects_obstacles() -> None:
    board = np.array(
        [
            [1, 2],
            [0, 91],  # obstacle at (1, 1) blocks tile (0, 1)=2 from falling below row 0
            [0, 3],
            [4, 0],
        ],
        dtype=int,
    )
    after, moved = LogicSolver.apply_gravity(board)
    expected = np.array(
        [
            [0, 2],
            [0, 91],
            [1, 0],
            [4, 3],
        ],
        dtype=int,
    )
    assert np.array_equal(after, expected)
    assert (2, 0) in moved
    assert (3, 1) in moved
    assert (1, 1) not in moved  # obstacle never moves


# ---------------------------------------------------------------------------
# 2. Deterministic natural cascade detection & background isolation
# ---------------------------------------------------------------------------


def test_natural_cascade_beats_non_cascade_match_of_same_base_size() -> None:
    """Two 3-matches exist; the one that drops tiles into a natural cascade must win."""
    cascade_board = [
        [2, 4, 3, 6, 2],  # (0,1)=4 drops to (1,1)
        [5, 4, 6, 2, 3],  # (1,1)=4 drops to (2,1) -> meets (3,1)=4 for vertical 3-match!
        [1, 2, 1, 1, 5],  # swap (2,0)<->(2,1) clears (2,1),(2,2),(2,3)
        [3, 4, 5, 2, 6],  # (3,1)=4 waits underneath (2,1)
        [5, 2, 3, 4, 2],
        [3, 6, 6, 5, 6],  # row 5 plain 3-match: swap (5,3)<->(5,4) (higher bottom weight, 0 cascade)
    ]

    solver_no_cascade = LogicSolver(search_depth=1, max_cascade_depth=0)
    solver_with_cascade = LogicSolver(search_depth=1, max_cascade_depth=4, cascade_weight=1.25)

    # Without cascade simulation, row 5 plain 3-match wins on bottom weight (250 > 160)
    assert solver_no_cascade.find_best_move(cascade_board) == ((5, 3), (5, 4))

    # With cascade simulation, row 2 match drops two 4s onto (3,1)=4 -> triggers cascade!
    score_cascade, _settled, waves = solver_with_cascade.simulate_move_with_cascades(
        np.array(cascade_board, dtype=int), ((2, 0), (2, 1))
    )
    assert waves >= 1
    assert score_cascade > 250
    assert solver_with_cascade.find_best_move(cascade_board) == ((2, 0), (2, 1))


def test_background_preexisting_match_ignored_during_cascades() -> None:
    """A pre-existing background match in another column must NOT be counted as a cascade."""
    board = np.array(
        [
            [1, 1, 2, 1, 5],
            [3, 4, 5, 6, 5],
            [4, 5, 6, 3, 5],  # pre-existing background vertical 3-match of 5s in col 4
            [5, 6, 3, 4, 2],
        ],
        dtype=int,
    )
    solver = LogicSolver(search_depth=1, max_cascade_depth=4)
    score, _settled, waves = solver.simulate_move_with_cascades(board, ((0, 2), (0, 3)))
    assert waves == 0
    assert score == 100


# ---------------------------------------------------------------------------
# 3. 2-ply lookahead & special tile spawn combo
# ---------------------------------------------------------------------------


def test_2ply_lookahead_prefers_move_unlocking_special_combo() -> None:
    """A Ply-1 3-match that drops a line special (16) onto a bomb special (25) beats a plain 4-match."""
    board = [
        [4, 6, 5, 4, 6],
        [16, 4, 3, 5, 4],  # (1,0)=16 (line special) will fall 1 row into (2,0)
        [1, 1, 5, 1, 6],   # swap (2,2)<->(2,3) clears (2,0..2) of 1s (+160)
        [25, 4, 6, 2, 5],  # (3,0)=25 (color-5 bomb special) waits underneath (2,0)!
        [6, 2, 2, 3, 2],   # swap (3,3)=2 <-> (4,3)=3 makes plain 4-match of 2s at (4,1..4) (+460)
    ]

    solver_1ply = LogicSolver(search_depth=1, max_cascade_depth=2)
    solver_2ply = LogicSolver(search_depth=2, ply2_discount=0.5, max_cascade_depth=2)

    # 1-ply greedily picks the 4-match on row 4 (460 > 160)
    assert solver_1ply.find_best_move(board) == ((3, 3), (4, 3))

    # 2-ply sees clearing (2,0..2) drops 16 onto (2,0) right above 25 at (3,0) -> +1650 combo on Ply 2!
    assert solver_2ply.find_best_move(board) == ((2, 2), (2, 3))


def test_ply1_four_match_spawns_line_special_for_ply2_combo() -> None:
    """A 4-match spawns a line special (10+color) so Ply 2 can pair it with an adjacent special."""
    board = np.array(
        [
            [5, 6, 3, 4, 5],
            [6, 1, 1, 2, 1],  # swap (1,3)=2 with (2,3)=1 makes 4-match of 1s at (1,1..4), spawning 11 at (1,3)
            [3, 4, 5, 1, 6],
            [4, 5, 6, 3, 4],
        ],
        dtype=int,
    )
    solver = LogicSolver(search_depth=2, max_cascade_depth=1)
    _score, settled, _waves = solver.simulate_move_with_cascades(board, ((1, 3), (2, 3)))
    assert int(settled[1, 3]) == 11


# ---------------------------------------------------------------------------
# 4. Config & 9x7 performance sanity check
# ---------------------------------------------------------------------------


def test_config_solver_2ply_validation() -> None:
    cfg = normalize_config(
        {
            "solver": {
                "search_depth": 2,
                "cascade_weight": 1.3,
                "ply2_discount": 0.45,
                "max_cascade_depth": 5,
                "ply2_top_k": 10,
            }
        }
    )
    assert cfg["solver"]["search_depth"] == 2
    assert cfg["solver"]["ply2_discount"] == pytest.approx(0.45)

    with pytest.raises(ValueError, match="search_depth"):
        normalize_config({"solver": {"search_depth": 3}})


def test_9x7_board_2ply_performance_under_200ms() -> None:
    """Full 9x7 board 2-ply search should stay fast enough for real-time play."""
    rng = np.random.default_rng(123)
    board = rng.integers(1, 7, size=(9, 7)).tolist()
    solver = LogicSolver(search_depth=2, max_cascade_depth=4, ply2_top_k=12)

    t0 = time.monotonic()
    _move = solver.find_best_move(board)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert elapsed_ms < 200.0, f"2-ply search took too long: {elapsed_ms:.1f}ms"
