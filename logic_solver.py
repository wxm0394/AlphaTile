"""Pure-Python match-three move search with special/obstacle awareness, gravity cascades, and 2-ply lookahead."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from tile_classifier import (
    RAINBOW_TILE_ID,
    is_obstacle,
    is_rainbow,
    is_special,
    tile_color,
)

Board = Sequence[Sequence[int]]
Move = tuple[tuple[int, int], tuple[int, int]]


class LogicSolver:
    """Find the highest-scoring adjacent swap using 1-ply/2-ply lookahead and gravity cascades.

    Supports normal tiles (1..6), colored special tiles (11..16 line, 21..26 bomb),
    rainbow wildcard tiles (30), and immovable obstacles (>=90).

    Scoring system:
    - Rainbow + Rainbow swap: +3000
    - Rainbow + Line/Bomb special swap: +2200
    - Special + Special swap: +1600
    - Rainbow + Normal tile swap: +1200
    - 5+ straight line match: +1000 (spawns rainbow 30 for lookahead)
    - T-shape / L-shape (intersecting horizontal & vertical runs >= 3): +500 (spawns bomb 20+color)
    - 4-match: +300 (spawns line 10+color)
    - Normal 3-match: +100
    - Bonus for triggering a colored special tile inside a normal match: +250 per special
    - Bottom-heavy weight: row_index * 10 per unique matched cell
    - Natural cascade waves: weighted by ``cascade_weight ** wave``
    - 2-ply lookahead: adds ``ply2_discount * best_followup_score`` on the post-gravity board
    """

    def __init__(
        self,
        allow_swap_empty: bool = False,
        *,
        search_depth: int = 2,
        cascade_weight: float = 1.25,
        ply2_discount: float = 0.50,
        max_cascade_depth: int = 4,
        ply2_top_k: int = 12,
    ) -> None:
        if search_depth not in (1, 2):
            raise ValueError(f"search_depth must be 1 or 2, got {search_depth}")
        if cascade_weight < 0:
            raise ValueError("cascade_weight must be >= 0")
        if not (0.0 <= ply2_discount <= 1.0):
            raise ValueError("ply2_discount must be in [0, 1]")
        if max_cascade_depth < 0:
            raise ValueError("max_cascade_depth must be >= 0")
        if ply2_top_k < 0:
            raise ValueError("ply2_top_k must be >= 0")

        self.allow_swap_empty = allow_swap_empty
        self.search_depth = int(search_depth)
        self.cascade_weight = float(cascade_weight)
        self.ply2_discount = float(ply2_discount)
        self.max_cascade_depth = int(max_cascade_depth)
        self.ply2_top_k = int(ply2_top_k)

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
        """Find connected same-color match components on the board."""
        rows, cols = board.shape
        runs: list[dict] = []

        # Horizontal runs by base color
        for r in range(rows):
            c = 0
            while c < cols:
                color = tile_color(int(board[r, c]))
                if color == 0:
                    c += 1
                    continue
                start_c = c
                while c < cols and tile_color(int(board[r, c])) == color:
                    c += 1
                length = c - start_c
                if length >= 3:
                    runs.append(
                        {
                            "cells": {(r, x) for x in range(start_c, c)},
                            "length": length,
                            "orientation": "h",
                            "color": color,
                        }
                    )

        # Vertical runs by base color
        for c in range(cols):
            r = 0
            while r < rows:
                color = tile_color(int(board[r, c]))
                if color == 0:
                    r += 1
                    continue
                start_r = r
                while r < rows and tile_color(int(board[r, c])) == color:
                    r += 1
                length = r - start_r
                if length >= 3:
                    runs.append(
                        {
                            "cells": {(y, c) for y in range(start_r, r)},
                            "length": length,
                            "orientation": "v",
                            "color": color,
                        }
                    )

        if not runs:
            return []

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
            color = group_runs[0]["color"]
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
                    "color": color,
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
        if match_type == "5":
            return 1000
        if match_type in ("T", "L"):
            return 500
        if match_type == "4":
            return 300
        if match_type == "3":
            return 100
        return 0

    @staticmethod
    def _spawned_special_id(match_type: str, color: int) -> int:
        """Return the special tile ID spawned by a 4/5/T/L match, or 0 for a normal 3-match."""
        if match_type == "5":
            return RAINBOW_TILE_ID
        if match_type in ("T", "L") and 1 <= color <= 6:
            return 20 + color
        if match_type == "4" and 1 <= color <= 6:
            return 10 + color
        return 0

    @staticmethod
    def _special_combo_score(val1: int, val2: int, r1: int, r2: int) -> int:
        """Return direct combo score when swapping special tiles (no 3-match needed)."""
        if is_rainbow(val1) and is_rainbow(val2):
            return 3000 + (r1 + r2) * 10
        if (is_rainbow(val1) and is_special(val2)) or (is_rainbow(val2) and is_special(val1)):
            return 2200 + (r1 + r2) * 10
        if is_special(val1) and is_special(val2):
            return 1600 + (r1 + r2) * 10
        if (is_rainbow(val1) and tile_color(val2) > 0) or (
            is_rainbow(val2) and tile_color(val1) > 0
        ):
            return 1200 + (r1 + r2) * 10
        return 0

    @classmethod
    def _calculate_total_score(cls, board: np.ndarray, components: list[dict]) -> int:
        """Calculate total score including deduplicated bottom-heavy & special trigger bonus."""
        total_score = sum(comp["score"] for comp in components)
        unique_cells: set[tuple[int, int]] = set()
        for comp in components:
            unique_cells.update(comp["cells"])
        for r, c in unique_cells:
            total_score += r * 10
            if is_special(int(board[r, c])):
                total_score += 250
        return total_score

    @staticmethod
    def apply_gravity(board: np.ndarray) -> tuple[np.ndarray, set[tuple[int, int]]]:
        """Apply segmented column gravity respecting immovable obstacles (>=90).

        Within each obstacle-free vertical segment of a column, non-zero movable
        tiles compact toward the bottom while emptied top slots become ``0``
        (unknown newly spawned tiles).

        Returns ``(new_board, moved_cells)`` where ``moved_cells`` lists all
        coordinates whose value changed as a result of falling.
        """
        rows, cols = board.shape
        out = board.copy()
        moved_cells: set[tuple[int, int]] = set()

        for c in range(cols):
            seg_start = 0
            while seg_start < rows:
                if is_obstacle(int(out[seg_start, c])):
                    seg_start += 1
                    continue
                seg_end = seg_start
                while seg_end < rows and not is_obstacle(int(out[seg_end, c])):
                    seg_end += 1

                # Compact non-zero movable tiles to the bottom of [seg_start, seg_end)
                movable = [
                    int(out[r, c]) for r in range(seg_start, seg_end) if int(out[r, c]) != 0
                ]
                pad_zeros = (seg_end - seg_start) - len(movable)
                new_col_seg = [0] * pad_zeros + movable
                for offset, new_val in enumerate(new_col_seg):
                    r = seg_start + offset
                    if int(out[r, c]) != new_val:
                        out[r, c] = new_val
                        if new_val != 0:
                            moved_cells.add((r, c))

                seg_start = seg_end

        return out, moved_cells

    @classmethod
    def _clear_components_and_spawn(
        cls,
        board: np.ndarray,
        components: list[dict],
        anchor_cells: set[tuple[int, int]] | None = None,
    ) -> None:
        """Clear matched cells in-place and optionally spawn special tiles for 4/5/T/L."""
        spawns: list[tuple[tuple[int, int], int]] = []
        for comp in components:
            special_id = cls._spawned_special_id(comp["type"], comp["color"])
            if special_id > 0:
                spawn_pos: tuple[int, int] | None = None
                if anchor_cells:
                    overlap = sorted(comp["cells"] & anchor_cells)
                    if overlap:
                        spawn_pos = overlap[0]
                if spawn_pos is None:
                    spawn_pos = max(comp["cells"])
                spawns.append((spawn_pos, special_id))

        for comp in components:
            for r, c in comp["cells"]:
                board[r, c] = 0

        for (sr, sc), special_id in spawns:
            board[sr, sc] = special_id

    @classmethod
    def _simulate_and_score(cls, board: np.ndarray, move: Move) -> int:
        """Simulate a single 1-ply swap and return its immediate heuristic score."""
        (r1, c1), (r2, c2) = move
        v1, v2 = int(board[r1, c1]), int(board[r2, c2])

        combo_score = cls._special_combo_score(v1, v2, r1, r2)
        if combo_score > 0:
            return combo_score

        board[r1, c1], board[r2, c2] = board[r2, c2], board[r1, c1]
        try:
            components = cls._find_match_components(
                board, required_cells={(r1, c1), (r2, c2)}
            )
            if not components:
                return 0
            return cls._calculate_total_score(board, components)
        finally:
            board[r1, c1], board[r2, c2] = board[r2, c2], board[r1, c1]

    def simulate_move_with_cascades(
        self,
        board: np.ndarray,
        move: Move,
    ) -> tuple[int, np.ndarray, int]:
        """Simulate a swap, clear matches, apply gravity, and resolve deterministic cascades.

        Returns ``(total_score, settled_board, cascade_waves)``.
        Returns ``(0, board, 0)`` if the swap produces no legal match or combo.
        """
        (r1, c1), (r2, c2) = move
        v1, v2 = int(board[r1, c1]), int(board[r2, c2])

        combo_score = self._special_combo_score(v1, v2, r1, r2)
        sim = board.copy()

        if combo_score > 0:
            # Approximate clear of the swapped special cells (+ same color for rainbow+normal)
            if is_rainbow(v1) and tile_color(v2) > 0:
                target_color = tile_color(v2)
                for r in range(sim.shape[0]):
                    for c in range(sim.shape[1]):
                        if tile_color(int(sim[r, c])) == target_color:
                            sim[r, c] = 0
            elif is_rainbow(v2) and tile_color(v1) > 0:
                target_color = tile_color(v1)
                for r in range(sim.shape[0]):
                    for c in range(sim.shape[1]):
                        if tile_color(int(sim[r, c])) == target_color:
                            sim[r, c] = 0
            sim[r1, c1] = 0
            sim[r2, c2] = 0
            total_score = combo_score
        else:
            sim[r1, c1], sim[r2, c2] = sim[r2, c2], sim[r1, c1]
            components = self._find_match_components(
                sim, required_cells={(r1, c1), (r2, c2)}
            )
            if not components:
                return 0, board, 0
            total_score = self._calculate_total_score(sim, components)
            self._clear_components_and_spawn(sim, components, anchor_cells={(r1, c1), (r2, c2)})

        # Resolve deterministic gravity cascades on known tiles
        cascade_waves = 0
        for wave in range(1, self.max_cascade_depth + 1):
            sim, moved_cells = self.apply_gravity(sim)
            if not moved_cells:
                break
            cascade_components = self._find_match_components(sim, required_cells=moved_cells)
            if not cascade_components:
                break
            cascade_waves += 1
            wave_score = self._calculate_total_score(sim, cascade_components)
            total_score += int(round(wave_score * (self.cascade_weight**wave)))
            self._clear_components_and_spawn(sim, cascade_components)

        # Ensure gravity is settled once more after final clear
        sim, _ = self.apply_gravity(sim)
        return total_score, sim, cascade_waves

    def _is_legal_swap(self, val1: int, val2: int) -> bool:
        """Return True if swapping two cells with values val1 and val2 is permitted."""
        if is_obstacle(val1) or is_obstacle(val2):
            return False
        if not self.allow_swap_empty and (val1 == 0 or val2 == 0):
            return False
        if val1 == val2 and not is_special(val1):
            return False
        return True

    @staticmethod
    def _normalize_move(move: Move) -> Move:
        a, b = move
        return (a, b) if a <= b else (b, a)

    def _candidate_moves(
        self,
        board: np.ndarray,
        banned: set[Move],
    ) -> list[tuple[Move, int, np.ndarray, tuple[int, int]]]:
        """Evaluate all legal 1-ply moves (+ natural cascades) on ``board``."""
        rows, cols = board.shape
        normalized_banned = {self._normalize_move(m) for m in banned}
        candidates: list[tuple[Move, int, np.ndarray, tuple[int, int]]] = []
        for r in range(rows):
            for c in range(cols):
                for nr, nc in ((r, c + 1), (r + 1, c)):
                    if nr >= rows or nc >= cols:
                        continue
                    move: Move = ((r, c), (nr, nc))
                    if self._normalize_move(move) in normalized_banned:
                        continue
                    if not self._is_legal_swap(int(board[r, c]), int(board[nr, nc])):
                        continue
                    score, settled, _waves = self.simulate_move_with_cascades(board, move)
                    if score > 0:
                        priority = (max(r, nr), max(c, nc))
                        candidates.append((move, score, settled, priority))
        return candidates

    def _best_followup_score(self, settled_board: np.ndarray) -> int:
        """Compute the best 1-ply (+ cascade) follow-up score on a post-gravity board."""
        rows, cols = settled_board.shape
        best_followup = 0
        for r in range(rows):
            for c in range(cols):
                for nr, nc in ((r, c + 1), (r + 1, c)):
                    if nr >= rows or nc >= cols:
                        continue
                    if not self._is_legal_swap(
                        int(settled_board[r, c]), int(settled_board[nr, nc])
                    ):
                        continue
                    score, _next_board, _waves = self.simulate_move_with_cascades(
                        settled_board, ((r, c), (nr, nc))
                    )
                    if score > best_followup:
                        best_followup = score
        return best_followup

    def evaluate_move(self, board_matrix: Board, move: Move) -> int:
        """Return full heuristic score (ply-1 + cascades + optional ply-2 lookahead)."""
        rows, cols = self._validate_board(board_matrix)
        if rows == 0 or cols == 0:
            return 0
        (r1, c1), (r2, c2) = move
        if not (0 <= r1 < rows and 0 <= c1 < cols and 0 <= r2 < rows and 0 <= c2 < cols):
            raise ValueError(f"Move {move} out of bounds for {rows}x{cols} board")
        if abs(r1 - r2) + abs(c1 - c2) != 1:
            return 0
        board = np.array(board_matrix, dtype=int)
        if not self._is_legal_swap(int(board[r1, c1]), int(board[r2, c2])):
            return 0
        ply1_score, settled, _waves = self.simulate_move_with_cascades(board, move)
        if ply1_score == 0:
            return 0
        if self.search_depth >= 2 and self.ply2_discount > 0.0:
            followup = self._best_followup_score(settled)
            return ply1_score + int(round(self.ply2_discount * followup))
        return ply1_score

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
        banned = {self._normalize_move(m) for m in banned_moves} if banned_moves else set()
        candidates = self._candidate_moves(board, banned)
        if not candidates:
            return None

        # Sort by ply-1 (+ cascade) score descending for top-K 2-ply beam pruning
        candidates.sort(key=lambda item: (item[1], item[3]), reverse=True)

        if self.search_depth == 1 or self.ply2_discount <= 0.0:
            return candidates[0][0]

        beam = candidates if self.ply2_top_k == 0 else candidates[: self.ply2_top_k]

        best_move: Move | None = None
        best_total = -1
        best_priority = (-1, -1)

        for move, ply1_score, settled, priority in beam:
            followup = self._best_followup_score(settled)
            total = ply1_score + int(round(self.ply2_discount * followup))
            if total > best_total or (total == best_total and priority > best_priority):
                best_total = total
                best_move = move
                best_priority = priority

        return best_move


if __name__ == "__main__":
    pass
