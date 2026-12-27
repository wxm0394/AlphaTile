"""Pure-Python match-three move search and scoring with connected-component heuristics."""

from __future__ import annotations

from typing import Sequence

import numpy as np

Board = Sequence[Sequence[int]]
Move = tuple[tuple[int, int], tuple[int, int]]


class LogicSolver:
    """Find the highest-scoring adjacent swap using connected-component heuristics.

    Scoring system (evaluated strictly on matches triggered by the swapped cells):
    - 5+ straight line match: +1000 points
    - T-shape / L-shape (intersecting horizontal & vertical runs >= 3): +500 points (once per component)
    - 4-match (straight line special): +300 points
    - Normal 3-match: +100 points
    - Bottom-heavy weight: row_index * 10 per unique matched cell (deduplicated across intersections)
    """

    def __init__(self, allow_swap_empty: bool = False) -> None:
        self.allow_swap_empty = allow_swap_empty

    @staticmethod
    def _validate_board(board: Board) -> tuple[int, int]:
        if isinstance(board, np.ndarray):
            if board.size == 0:
                return 0, 0
            if board.ndim != 2:
                raise ValueError("Board must be 2-dimensional")
            rows, cols = board.shape
        else:
            if not board:
                return 0, 0
            rows = len(board)
            if rows == 0:
                return 0, 0
            cols = len(board[0])
            if any(len(row) != cols for row in board):
                raise ValueError("Board must be rectangular")
        return rows, cols

    @classmethod
    def _find_match_components(
        cls,
        board: np.ndarray,
        required_cells: set[tuple[int, int]] | None = None,
    ) -> list[dict]:
        """Find connected same-color match components on the board.

        Horizontal and vertical runs of length >= 3 that share a cell are merged
        into a single component so T/L intersections are scored once and their
        shared cells are never double-weighted.

        When ``required_cells`` is provided, only components containing at least
        one cell from ``required_cells`` are returned.
        """
        rows, cols = board.shape
        runs: list[dict] = []

        # Horizontal runs
        for r in range(rows):
            c = 0
            while c < cols:
                value = int(board[r, c])
                if value == 0:
                    c += 1
                    continue
                start_c = c
                while c < cols and int(board[r, c]) == value:
                    c += 1
                length = c - start_c
                if length >= 3:
                    runs.append(
                        {
                            "cells": {(r, x) for x in range(start_c, c)},
                            "length": length,
                            "orientation": "h",
                            "value": value,
                        }
                    )

        # Vertical runs
        for c in range(cols):
            r = 0
            while r < rows:
                value = int(board[r, c])
                if value == 0:
                    r += 1
                    continue
                start_r = r
                while r < rows and int(board[r, c]) == value:
                    r += 1
                length = r - start_r
                if length >= 3:
                    runs.append(
                        {
                            "cells": {(y, c) for y in range(start_r, r)},
                            "length": length,
                            "orientation": "v",
                            "value": value,
                        }
                    )

        if not runs:
            return []

        # Merge runs that share at least one cell (same cell implies same tile value)
        n = len(runs)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        cell_to_run: dict[tuple[int, int], int] = {}
        for idx, run in enumerate(runs):
            for cell in run["cells"]:
                if cell in cell_to_run:
                    union(idx, cell_to_run[cell])
                else:
                    cell_to_run[cell] = idx

        grouped: dict[int, list[dict]] = {}
        for idx, run in enumerate(runs):
            grouped.setdefault(find(idx), []).append(run)

        components: list[dict] = []
        for group_runs in grouped.values():
            cells: set[tuple[int, int]] = set()
            max_h = 0
            max_v = 0
            for run in group_runs:
                cells.update(run["cells"])
                if run["orientation"] == "h":
                    max_h = max(max_h, run["length"])
                else:
                    max_v = max(max_v, run["length"])

            if required_cells is not None and cells.isdisjoint(required_cells):
                continue

            match_type = cls._classify_component(max_h, max_v, group_runs)
            base_score = cls._match_base_score(match_type)
            components.append(
                {
                    "cells": cells,
                    "type": match_type,
                    "max_h": max_h,
                    "max_v": max_v,
                    "score": base_score,
                }
            )

        return components

    @staticmethod
    def _classify_component(max_h: int, max_v: int, group_runs: list[dict]) -> str:
        """Classify a merged match component as '5', 'T', 'L', '4', or '3'."""
        if max_h >= 5 or max_v >= 5:
            return "5"
        if max_h >= 3 and max_v >= 3:
            h_cells = set().union(*(r["cells"] for r in group_runs if r["orientation"] == "h"))
            v_cells = set().union(*(r["cells"] for r in group_runs if r["orientation"] == "v"))
            intersections = h_cells & v_cells
            for ir, ic in intersections:
                has_up = (ir - 1, ic) in v_cells
                has_down = (ir + 1, ic) in v_cells
                has_left = (ir, ic - 1) in h_cells
                has_right = (ir, ic + 1) in h_cells
                if (has_up and has_down) or (has_left and has_right):
                    return "T"
            return "L"
        if max_h == 4 or max_v == 4:
            return "4"
        return "3"

    @staticmethod
    def _match_base_score(match_type: str) -> int:
        """Get base score for a match component type."""
        if match_type == "5":
            return 1000
        if match_type in ("T", "L"):
            return 500
        if match_type == "4":
            return 300
        if match_type == "3":
            return 100
        return 0

    @classmethod
    def _calculate_total_score(cls, components: list[dict]) -> int:
        """Calculate total score including deduplicated bottom-heavy cell weight."""
        total_score = sum(comp["score"] for comp in components)
        unique_cells: set[tuple[int, int]] = set()
        for comp in components:
            unique_cells.update(comp["cells"])
        total_score += sum(r * 10 for r, _ in unique_cells)
        return total_score

    @classmethod
    def _simulate_and_score(cls, board: np.ndarray, move: Move) -> int:
        """Simulate a swap and return the heuristic score for matches triggered by it."""
        (r1, c1), (r2, c2) = move

        # Perform swap
        board[r1, c1], board[r2, c2] = board[r2, c2], board[r1, c1]
        try:
            components = cls._find_match_components(
                board, required_cells={(r1, c1), (r2, c2)}
            )
            if not components:
                return 0
            return cls._calculate_total_score(components)
        finally:
            # Always restore board state
            board[r1, c1], board[r2, c2] = board[r2, c2], board[r1, c1]

    def _is_legal_swap(self, val1: int, val2: int) -> bool:
        """Return True if swapping two cells with values val1 and val2 is permitted."""
        if val1 == val2:
            return False
        if not self.allow_swap_empty and (val1 == 0 or val2 == 0):
            return False
        return True

    def find_best_move(
        self,
        board_matrix: Board,
        banned_moves: set[Move] | None = None,
    ) -> Move | None:
        """Return the highest-scoring adjacent swap, or None if no valid move exists."""
        rows, cols = self._validate_board(board_matrix)
        if rows == 0 or cols == 0:
            return None

        board = np.array(board_matrix, dtype=int)
        best_move: Move | None = None
        best_score = 0
        best_priority = (-1, -1)

        banned = banned_moves or set()

        for r in range(rows):
            for c in range(cols):
                for nr, nc in ((r, c + 1), (r + 1, c)):
                    if nr >= rows or nc >= cols:
                        continue
                    move: Move = ((r, c), (nr, nc))
                    if move in banned:
                        continue
                    if not self._is_legal_swap(int(board[r, c]), int(board[nr, nc])):
                        continue
                    score = self._simulate_and_score(board, move)
                    if score > 0:
                        priority = (max(r, nr), max(c, nc))
                        if score > best_score or (
                            score == best_score and priority > best_priority
                        ):
                            best_score = score
                            best_move = move
                            best_priority = priority

        return best_move


if __name__ == "__main__":
    pass
