"""FastMCP server exposing match-three benchmark tools.

Wraps the existing `simulator.py` physics engine and the refactored
`logic_solver.py` (which now supports dynamic scoring weights) behind a
single MCP tool: `run_benchmark`.

Run with:
    python mcp_server.py
or, for stdio transport (default for MCP clients):
    fastmcp run mcp_server.py

The server exposes one tool:

    run_benchmark(
        episodes=100,
        weight_5=1000,
        weight_t=500,
        weight_4=300,
        weight_3=100,
        bottom_weight_multiplier=10,
    ) -> str  # JSON string with benchmark statistics
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

import numpy as np

from logic_solver import LogicSolver
from simulator import (
    ROWS,
    COLS,
    TILE_MIN,
    TILE_MAX,
    run_swap_simulation,
)


# ─── FastMCP bootstrap ─────────────────────────────────────────────────

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:  # pragma: no cover - graceful failure with guidance
    raise ImportError(
        "The 'mcp' package is required to run this server. "
        "Install it with: pip install \"mcp[cli]\""
    )

mcp = FastMCP("match3-benchmark")


# ─── benchmark harness ─────────────────────────────────────────────────

def _random_board(rows: int = ROWS, cols: int = COLS) -> np.ndarray:
    """Generate a random 9x7 board with tile values in [TILE_MIN, TILE_MAX]."""
    return np.random.randint(TILE_MIN, TILE_MAX + 1, size=(rows, cols), dtype=int)


def _run_benchmark_impl(
    episodes: int,
    weight_5: int,
    weight_t: int,
    weight_4: int,
    weight_3: int,
    bottom_weight_multiplier: int,
) -> Dict[str, Any]:
    """Core benchmark loop shared by the MCP tool and direct callers.

    Each episode:
      1. Generates a fresh random 9x7 board.
      2. Uses a weight-configured LogicSolver to pick the best move.
      3. If a move exists, runs the full cascade via simulator.run_swap_simulation.
      4. Accumulates score, move count, and dead-board occurrences.

    Returns a dict with avg_score_per_game, avg_moves_per_game,
    dead_board_rate, and time_taken_sec.
    """
    solver = LogicSolver(
        weight_5=weight_5,
        weight_t=weight_t,
        weight_l=weight_t,  # L-shapes share the T/bomb weight by convention
        weight_4=weight_4,
        weight_3=weight_3,
        weight_bottom_multiplier=bottom_weight_multiplier,
    )

    total_score = 0
    total_moves = 0
    dead_boards = 0
    episodes = max(1, int(episodes))

    start = time.perf_counter()
    for _ in range(episodes):
        board = _random_board()
        move = solver.find_best_move(board)
        if move is None:
            dead_boards += 1
            continue

        (r1, c1), (r2, c2) = move
        result = run_swap_simulation(board, r1, c1, r2, c2, max_cascade=50)
        total_score += int(result["cascade"]["total_score"])
        total_moves += 1
    elapsed = time.perf_counter() - start

    return {
        "avg_score_per_game": round(total_score / episodes, 2),
        "avg_moves_per_game": round(total_moves / episodes, 4),
        "dead_board_rate": round(dead_boards / episodes, 4),
        "time_taken_sec": round(elapsed, 4),
    }


# ─── MCP tool ──────────────────────────────────────────────────────────

@mcp.tool()
def run_benchmark(
    episodes: int = 100,
    weight_5: int = 1000,
    weight_t: int = 500,
    weight_4: int = 300,
    weight_3: int = 100,
    bottom_weight_multiplier: int = 10,
) -> str:
    """Run N episodes of match-three simulation and return benchmark stats.

    Uses the offline physics engine (simulator.py) and a weight-configured
    LogicSolver (logic_solver.py) to evaluate scoring heuristics.

    Args:
        episodes: Number of simulated games to run (default 100).
        weight_5: Base score for a 5-match (default 1000).
        weight_t: Base score for T/L-shape bomb matches (default 500).
        weight_4: Base score for a 4-match (default 300).
        weight_3: Base score for a normal 3-match (default 100).
        bottom_weight_multiplier: Multiplier for row-index bottom-heavy
            weighting (default 10).

    Returns:
        JSON string with keys:
        - avg_score_per_game: mean cascade score per episode
        - avg_moves_per_game: mean valid moves executed per episode
        - dead_board_rate: fraction of episodes with no legal move
        - time_taken_sec: wall-clock time for the whole benchmark
    """
    stats = _run_benchmark_impl(
        episodes=episodes,
        weight_5=weight_5,
        weight_t=weight_t,
        weight_4=weight_4,
        weight_3=weight_3,
        bottom_weight_multiplier=bottom_weight_multiplier,
    )
    return json.dumps(stats, ensure_ascii=False)


# ─── entry point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    # When run directly, start the MCP server over stdio (default transport).
    mcp.run()
