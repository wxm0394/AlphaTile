"""Pure-Numpy offline match-three physics engine with cascade simulation.

Implements 9x7 board state transfer:
  Swap -> Identify matches -> Score -> Vertical gravity fall -> Top random fill -> Cascade loop
Supports obstacles (negative values -1 = immovable crate, destroyed on adjacent match).
"""

from __future__ import annotations

from typing import Sequence, List, Tuple, Optional
import numpy as np

Board = Sequence[Sequence[int]]

# ─── constants ──────────────────────────────────────────────────────
EMPTY = 0          # empty cell
CRATE = -1         # immovable obstacle
TILE_MIN = 1       # smallest tile type
TILE_MAX = 6       # largest tile type (6 colours)

ROWS = 9
COLS = 7


# ─── low-level board helpers ─────────────────────────────────────────

def _validate_board(board: Board) -> np.ndarray:
    """Convert to numpy array and verify rectangular shape matching 9×7."""
    arr = np.array(board, dtype=int)
    if arr.shape != (ROWS, COLS):
        raise ValueError(f"Board must be {ROWS}×{COLS}, got {arr.shape}")
    return arr


def _in_bounds(r: int, c: int) -> bool:
    return 0 <= r < ROWS and 0 <= c < COLS


def _same_value(a: int, b: int) -> bool:
    return a == b and a > 0  # both non-zero same colour


# ─── match detection ─────────────────────────────────────────────────

def _find_runs(arr_1d: np.ndarray) -> List[Tuple[int, int, int]]:
    """Return list of (start, end, length) for consecutive equal >0 values."""
    runs: List[Tuple[int, int, int]] = []
    i = 0
    n = len(arr_1d)
    while i < n:
        if arr_1d[i] <= 0:
            i += 1
            continue
        j = i + 1
        while j < n and arr_1d[j] == arr_1d[i]:
            j += 1
        length = j - i
        if length >= 3:
            runs.append((i, j, length))
        i = j
    return runs


def _find_matches(board: np.ndarray) -> dict:
    """Scan board and return all matched cell-sets with their types.

    Returns:
        {
            'h_runs': list of (row, start_col, end_col, length),
            'v_runs': list of (col, start_row, end_row, length),
            'cells': set of (r,c) that are part of any match,
            'intersections': set of (r,c) belonging to both a horizontal and vertical run,
        }
    """
    h_runs: List[Tuple[int, int, int, int]] = []  # (r, c_start, c_end_excl, length)
    v_runs: List[Tuple[int, int, int, int]] = []  # (c, r_start, r_end_excl, length)
    matched_cells: set[Tuple[int, int]] = set()

    # horizontal runs
    for r in range(ROWS):
        runs = _find_runs(board[r, :])
        for c_start, c_end, length in runs:
            h_runs.append((r, c_start, c_end, length))
            for c in range(c_start, c_end):
                matched_cells.add((r, c))

    # vertical runs
    for c in range(COLS):
        col = board[:, c]
        runs = _find_runs(col)
        for r_start, r_end, length in runs:
            v_runs.append((c, r_start, r_end, length))
            for r in range(r_start, r_end):
                matched_cells.add((r, c))

    # intersections
    h_cells: set[Tuple[int, int]] = set()
    for r, c_start, c_end, _ in h_runs:
        for c in range(c_start, c_end):
            h_cells.add((r, c))

    v_cells: set[Tuple[int, int]] = set()
    for c, r_start, r_end, _ in v_runs:
        for r in range(r_start, r_end):
            v_cells.add((r, c))

    intersections = h_cells & v_cells

    return {
        'h_runs': h_runs,
        'v_runs': v_runs,
        'cells': matched_cells,
        'intersections': intersections,
    }


# ─── cascade core ────────────────────────────────────────────────────

def _apply_gravity(board: np.ndarray) -> np.ndarray:
    """Drop tiles down within each column, pushing EMPTY to the top.

    Obstacles (-1) are treated as immovable and stay in place;
    only positive tile values participate in falling.
    """
    res = board.copy()
    for c in range(COLS):
        # Obstacles separate a column into independent falling regions.
        boundaries = [-1, *np.flatnonzero(board[:, c] < 0), ROWS]
        for upper, lower in zip(boundaries, boundaries[1:]):
            segment = board[upper + 1:lower, c]
            tiles = segment[segment > 0]
            res[upper + 1:lower, c] = EMPTY
            if len(tiles):
                res[lower - len(tiles):lower, c] = tiles
    return res


def _refill_top(board: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Randomly fill empty (zero) cells at the top of each column with new tiles.

    New tiles are random values in [TILE_MIN, TILE_MAX].
    Obstacles (-1) are left untouched.
    """
    res = board.copy()
    for c in range(COLS):
        column = board[:, c]
        zero_mask = column == EMPTY
        n_zero = int(zero_mask.sum())
        if n_zero == 0:
            continue
        # generate random tiles
        if rng is None:
            new_tiles = np.random.randint(TILE_MIN, TILE_MAX + 1, size=n_zero, dtype=int)
        else:
            new_tiles = rng.integers(TILE_MIN, TILE_MAX + 1, size=n_zero)
        # place them in zero slots from bottom to top
        zero_indices = np.where(zero_mask)[0]
        # assign from bottom (last index) upward
        for idx, val in zip(zero_indices[-n_zero:], new_tiles):
            res[idx, c] = val
    return res


def _cascade_step(board: np.ndarray, rng: np.random.Generator | None = None) -> Tuple[np.ndarray, int]:
    """One cascade cycle: find matches -> score -> remove -> gravity -> refill.

    Returns (new_board, points_scored_this_step).
    If no matches found, board is returned unchanged and score=0.
    """
    matches = _find_matches(board)
    n_matched = len(matches['cells'])

    if n_matched == 0:
        return board, 0

    # Score: each matched cell contributes 100 base, +5 per intersection
    base_score = n_matched * 100
    inter_bonus = len(matches['intersections']) * 5
    step_score = base_score + inter_bonus

    # Remove matched cells (set to EMPTY)
    remove_set = set(matches['cells'])

    # Additionally, any crate (-1) that is 4-adjacent to a matched tile is destroyed
    for r in range(ROWS):
        for c in range(COLS):
            if board[r, c] == CRATE:
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if _in_bounds(nr, nc) and (nr, nc) in matches['cells']:
                        remove_set.add((r, c))
                        break

    # Apply removals
    board = board.copy()
    for r, c in remove_set:
        board[r, c] = EMPTY

    # Gravity then refill
    board = _apply_gravity(board)
    board = _refill_top(board) if rng is None else _refill_top(board, rng)

    return board, step_score


def simulate_cascade(
    initial_board: np.ndarray,
    max_steps: int = 50,
    rng: np.random.Generator | None = None,
) -> dict:
    """Run the full cascade process until no matches remain.

    Returns:
        {
            'total_steps': number of cascade steps executed,
            'total_score': cumulative score across all steps,
            'final_board': board state after all cascades,
            'step_scores': list of scores per step,
            'step_histories': list of match-sets per step (for debugging),
        }
    """
    if max_steps < 0:
        raise ValueError("max_steps must be non-negative")
    board = _validate_board(initial_board)
    total_score = 0
    step_scores: List[int] = []
    step_histories: List[dict] = []

    for step in range(max_steps):
        matches_before = _find_matches(board)
        board, step_score = _cascade_step(board, rng)
        total_score += step_score
        step_scores.append(step_score)
        if step_score > 0:
            step_histories.append(matches_before)
        else:
            step_histories.append({})

        if step_score == 0:
            break

    return {
        'total_steps': len(step_scores),
        'total_score': total_score,
        'final_board': board,
        'step_scores': step_scores,
        'step_histories': step_histories,
    }


# ─── swap operation ──────────────────────────────────────────────────

def _perform_swap(board: np.ndarray, r1: int, c1: int, r2: int, c2: int) -> np.ndarray:
    """Swap two adjacent cells (must be horizontally or vertically adjacent)."""
    res = board.copy()
    res[r1, c1], res[r2, c2] = res[r2, c2], res[r1, c1]
    return res


# ─── high-level API ──────────────────────────────────────────────────

def run_swap_simulation(
    board: Board,
    r1: int, c1: int, r2: int, c2: int,
    max_cascade: int = 50,
) -> dict:
    """End-to-end simulation of a single swap and all subsequent cascades.

    Args:
        board: 9×7 initial board (sequence of sequences)
        r1,c1,r2,c2: coordinates of the swap (must be adjacent)
        max_cascade: maximum cascade steps to prevent infinite loop

    Returns:
        dict with keys:
        - 'pre_board': board before swap
        - 'post_swap': board immediately after swap (before cascade)
        - 'cascade': result of simulate_cascade
        - 'valid': whether the swap produced at least one match
    """
    arr = _validate_board(board)
    post = _perform_swap(arr, r1, c1, r2, c2)
    cascade = simulate_cascade(post, max_cascade)
    valid = cascade['total_score'] > 0
    return {
        'pre_board': arr,
        'post_swap': post,
        'cascade': cascade,
        'valid': valid,
    }


# ─── obstacle handling helpers ───────────────────────────────────────

def set_crate(board: Board, r: int, c: int, value: int = CRATE) -> np.ndarray:
    """Place an immovable crate at (r,c). Returns new numpy board."""
    arr = _validate_board(board)
    if _in_bounds(r, c):
        arr[r, c] = value
    return arr


def is_crate(board: np.ndarray, r: int, c: int) -> bool:
    return bool(_in_bounds(r, c) and board[r, c] == CRATE)


def is_empty(board: np.ndarray, r: int, c: int) -> bool:
    return bool(_in_bounds(r, c) and board[r, c] == EMPTY)


if __name__ == "__main__":
    # Quick demo: a board with a ready 3-match horizontally at bottom row
    # Row 8: [1, 1, 0, 1, 0, 0, 0] -> swap (8,2) with (8,3) makes [1, 1, 1, 0, 0, 0, 0]
    demo_board = np.array([
        [1, 2, 3, 4, 5, 6, 1],
        [2, 3, 4, 5, 6, 1, 2],
        [3, 4, 5, 6, 1, 2, 3],
        [4, 5, 6, 1, 2, 3, 4],
        [5, 6, 1, 2, 3, 4, 5],
        [6, 1, 2, 3, 4, 5, 6],
        [1, 2, 3, 4, 5, 6, 1],
        [2, 3, 4, 5, 6, 1, 2],
        [1, 1, 0, 1, 0, 0, 0],  # swap (8,2)<->(8,3) -> 3-match at cols 0,1,2
    ], dtype=int)

    # swap (8,2) with (8,3) to create a 3-match at bottom row
    result = run_swap_simulation(demo_board, 8, 2, 8, 3)
    print("Demo swap simulation:")
    print(f"  Valid: {result['valid']}")
    print(f"  Total cascade steps: {result['cascade']['total_steps']}")
    print(f"  Total score: {result['cascade']['total_score']}")
    print(f"  Post-swap board:\n{result['post_swap']}")
    print(f"  Final board:\n{result['cascade']['final_board']}")
