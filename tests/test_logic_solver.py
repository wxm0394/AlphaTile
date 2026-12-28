"""Offline unit tests for LogicSolver covering all Stage-1 bug fixes."""

from __future__ import annotations

import numpy as np
import pytest

from logic_solver import LogicSolver


def test_background_preexisting_match_does_not_pollute_unrelated_swaps() -> None:
    """Bug 1 fix: pre-existing matches elsewhere on the board must be ignored."""
    board = [
        [1, 2, 3, 4],
        [3, 4, 1, 2],
        [2, 1, 4, 3],
        [5, 5, 5, 5],  # pre-existing background match
    ]
    solver = LogicSolver()
    assert LogicSolver._simulate_and_score(np.array(board, dtype=int), ((0, 0), (0, 1))) == 0
    assert solver.find_best_move(board) is None


def test_swap_with_empty_tile_disallowed_by_default_and_optional() -> None:
    """Bug 2 fix: swapping with 0 (empty/unrecognized) is forbidden by default."""
    board = [
        [1, 0, 1, 1],
        [2, 3, 4, 5],
        [3, 4, 5, 2],
        [4, 5, 2, 3],
    ]
    assert LogicSolver(allow_swap_empty=False).find_best_move(board) is None
    assert LogicSolver(allow_swap_empty=True).find_best_move(board) == ((0, 0), (0, 1))


def test_same_color_swap_skipped() -> None:
    """Swapping two identical tiles is never a legal move."""
    board = [
        [1, 1, 2, 3],
        [3, 4, 5, 6],
        [4, 5, 6, 3],
        [5, 6, 3, 4],
    ]
    solver = LogicSolver()
    assert solver._is_legal_swap(1, 1) is False
    assert solver.find_best_move(board) is None


def test_tl_intersection_scored_once_and_no_double_cell_weight() -> None:
    """Bug 3 fix: T/L intersection scores +500 once and weights 5 unique cells."""
    board = np.array(
        [
            [3, 4, 5, 6, 3],
            [4, 5, 1, 3, 4],
            [1, 1, 2, 1, 5],
            [5, 6, 1, 4, 6],
            [6, 3, 4, 5, 2],
        ],
        dtype=int,
    )
    score = LogicSolver._simulate_and_score(board, ((2, 2), (2, 3)))
    # Unique cells in T-shape: (2,0), (2,1), (2,2), (1,2), (3,2)
    # Base score: 500 (T-shape once, NOT 1000)
    # Bottom weight: 20 + 20 + 20 + 10 + 30 = 100
    assert score == 600


def test_four_by_three_intersection_classified_as_tl_bomb() -> None:
    """A 4-run intersecting a 3-run should merge into one T/L component (+500)."""
    board = np.array(
        [
            [3, 4, 6, 5, 6],
            [4, 5, 1, 6, 3],
            [1, 1, 2, 1, 4],
            [5, 6, 1, 3, 5],
            [6, 3, 1, 4, 2],
        ],
        dtype=int,
    )
    score = LogicSolver._simulate_and_score(board, ((2, 2), (2, 3)))
    # Unique cells: (2,0),(2,1),(2,2) + (1,2),(3,2),(4,2) = 6 unique cells
    # Base score: 500 (T-shape)
    # Bottom weight: 20+20+20 + 10+30+40 = 140
    assert score == 640


def test_five_match_strictly_beats_tl_shape() -> None:
    """5-match (+1000) must beat T-shape (+500) even when T-shape is lower on the board."""
    board = [
        [1, 1, 2, 1, 1],  # swap (0,2)<->(1,2) gives 5-match (+1000)
        [3, 4, 1, 5, 6],
        [4, 5, 6, 3, 4],
        [5, 6, 3, 4, 5],
        [3, 3, 4, 3, 6],  # swap (4,2)<->(4,3) gives T-shape of 3s (+500)
        [6, 4, 3, 5, 2],
    ]
    solver = LogicSolver()
    assert solver.find_best_move(board) == ((0, 2), (1, 2))


def test_banned_moves_are_skipped() -> None:
    board = [
        [1, 1, 2, 1],
        [3, 4, 5, 6],
        [4, 5, 6, 3],
        [2, 2, 3, 2],
    ]
    solver = LogicSolver(search_depth=1)
    best = solver.find_best_move(board)
    assert best == ((3, 2), (3, 3))
    second = solver.find_best_move(board, banned_moves={best})
    assert second == ((0, 2), (0, 3))


def test_reverse_banned_moves_hit_blacklist() -> None:
    """Banning a move in reverse order ((b, a)) must still match ((a, b))."""
    board = [
        [1, 1, 2, 1],
        [3, 4, 5, 6],
        [4, 5, 6, 3],
        [2, 2, 3, 2],
    ]
    solver = LogicSolver(search_depth=1)
    best = solver.find_best_move(board)
    assert best == ((3, 2), (3, 3))

    # Pass the reverse move ((3, 3), (3, 2)) in banned_moves
    reverse_best = (((3, 3), (3, 2)))
    second = solver.find_best_move(board, banned_moves={reverse_best})
    assert second == ((0, 2), (0, 3))


def test_evaluate_move_rejects_out_of_bounds_and_illegal_swaps() -> None:
    """evaluate_move raises ValueError for out-of-bounds, returns 0 for illegal or non-adjacent moves."""
    board = [
        [1, 1, 2, 3],
        [3, 4, 5, 6],
        [4, 5, 6, 3],
        [5, 6, 3, 4],
    ]
    solver = LogicSolver()

    # Out of bounds -> raise ValueError
    with pytest.raises(ValueError, match="out of bounds"):
        solver.evaluate_move(board, ((0, 0), (4, 0)))

    # Non-adjacent swap -> return 0
    assert solver.evaluate_move(board, ((0, 0), (0, 2))) == 0

    # Same color tile swap -> illegal swap -> return 0
    assert solver.evaluate_move(board, ((0, 0), (0, 1))) == 0


def test_non_rectangular_board_raises() -> None:
    with pytest.raises(ValueError, match="rectangular"):
        LogicSolver().find_best_move([[1, 2], [3]])
