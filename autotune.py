#!/usr/bin/env python3
"""Auto-tuning script for match-three LogicSolver weights.

Performs random search over 20 parameter combinations, each evaluated with
100 simulated games. Updates logic_solver.py with the best-found weights.
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from logic_solver import LogicSolver
from simulator import (
    ROWS,
    COLS,
    TILE_MIN,
    TILE_MAX,
    run_swap_simulation,
)


# ─── search space ────────────────────────────────────────────────────────

WEIGHT_3_FIXED = 100
WEIGHT_4_RANGE = (200, 800)
WEIGHT_T_RANGE = (400, 1000)
WEIGHT_5_RANGE = (1000, 5000)
BOTTOM_MULT_RANGE = (5, 50)

N_COMBINATIONS = 20
EPISODES_PER_COMBO = 100
SEED = 42


# ─── benchmark harness (copied from mcp_server.py) ──────────────────────

def _random_board(rows: int = ROWS, cols: int = COLS) -> np.ndarray:
    return np.random.randint(TILE_MIN, TILE_MAX + 1, size=(rows, cols), dtype=int)


def run_benchmark(
    episodes: int,
    weight_5: int,
    weight_t: int,
    weight_4: int,
    weight_3: int,
    bottom_weight_multiplier: int,
) -> Dict[str, Any]:
    """Run N episodes and return aggregate statistics."""
    solver = LogicSolver(
        weight_5=weight_5,
        weight_t=weight_t,
        weight_l=weight_t,  # L shares T weight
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


# ─── parameter generation ───────────────────────────────────────────────

def generate_combinations(n: int, seed: int = SEED) -> List[Dict[str, int]]:
    """Generate n random parameter combinations within the search space."""
    random.seed(seed)
    np.random.seed(seed)

    combos = []
    for _ in range(n):
        combo = {
            "weight_3": WEIGHT_3_FIXED,
            "weight_4": random.randint(*WEIGHT_4_RANGE),
            "weight_t": random.randint(*WEIGHT_T_RANGE),
            "weight_5": random.randint(*WEIGHT_5_RANGE),
            "bottom_weight_multiplier": random.randint(*BOTTOM_MULT_RANGE),
        }
        combos.append(combo)
    return combos


# ─── self-modification of logic_solver.py ───────────────────────────────

def update_logic_solver_defaults(best_params: Dict[str, int]) -> None:
    """Rewrite logic_solver.py DEFAULT_* constants and __init__ defaults."""
    path = Path("logic_solver.py")
    content = path.read_text(encoding="utf-8")

    # Update DEFAULT_MATCH_BASE_SCORES dict
    content = re.sub(
        r'DEFAULT_MATCH_BASE_SCORES: Dict\[str, int\] = \{[^}]+\}',
        f'DEFAULT_MATCH_BASE_SCORES: Dict[str, int] = {{\n'
        f'    "5": {best_params["weight_5"]},\n'
        f'    "T": {best_params["weight_t"]},\n'
        f'    "L": {best_params["weight_t"]},\n'
        f'    "4": {best_params["weight_4"]},\n'
        f'    "3": {best_params["weight_3"]},\n'
        f'}}',
        content,
        flags=re.DOTALL,
    )

    # Update DEFAULT_BOTTOM_WEIGHT_MULTIPLIER
    content = re.sub(
        r'DEFAULT_BOTTOM_WEIGHT_MULTIPLIER: int = \d+',
        f'DEFAULT_BOTTOM_WEIGHT_MULTIPLIER: int = {best_params["bottom_weight_multiplier"]}',
        content,
    )

    path.write_text(content, encoding="utf-8")
    print(f"\n✅ Updated logic_solver.py with new defaults:")
    print(f"   weight_5={best_params['weight_5']}, weight_t={best_params['weight_t']}, "
          f"weight_4={best_params['weight_4']}, weight_3={best_params['weight_3']}, "
          f"bottom_weight_multiplier={best_params['bottom_weight_multiplier']}")


# ─── main autotune loop ─────────────────────────────────────────────────

def main() -> None:
    print("=" * 70)
    print("🔬  Match-Three Weight Auto-Tuner  —  20 combos × 100 episodes")
    print("=" * 70)
    print(f"Search space:")
    print(f"  weight_3: {WEIGHT_3_FIXED} (fixed)")
    print(f"  weight_4: {WEIGHT_4_RANGE[0]}–{WEIGHT_4_RANGE[1]}")
    print(f"  weight_t: {WEIGHT_T_RANGE[0]}–{WEIGHT_T_RANGE[1]}")
    print(f"  weight_5: {WEIGHT_5_RANGE[0]}–{WEIGHT_5_RANGE[1]}")
    print(f"  bottom_weight_multiplier: {BOTTOM_MULT_RANGE[0]}–{BOTTOM_MULT_RANGE[1]}")
    print(f"  combos: {N_COMBINATIONS}, episodes/combo: {EPISODES_PER_COMBO}")
    print("-" * 70)

    combos = generate_combinations(N_COMBINATIONS)
    results: List[Tuple[Dict[str, int], Dict[str, Any]]] = []

    for i, params in enumerate(combos, 1):
        print(f"\n[{i}/{N_COMBINATIONS}] Testing: {params}")
        stats = run_benchmark(
            episodes=EPISODES_PER_COMBO,
            weight_5=params["weight_5"],
            weight_t=params["weight_t"],
            weight_4=params["weight_4"],
            weight_3=params["weight_3"],
            bottom_weight_multiplier=params["bottom_weight_multiplier"],
        )
        results.append((params, stats))
        print(f"    → avg_score={stats['avg_score_per_game']:.2f}, "
              f"avg_moves={stats['avg_moves_per_game']:.4f}, "
              f"dead_rate={stats['dead_board_rate']:.4f}, "
              f"time={stats['time_taken_sec']:.2f}s")

    # Sort by avg_score_per_game descending
    results.sort(key=lambda x: x[1]["avg_score_per_game"], reverse=True)

    # Print leaderboard
    print("\n" + "=" * 70)
    print("🏆  TOP 3 WEIGHT COMBINATIONS")
    print("=" * 70)
    for rank, (params, stats) in enumerate(results[:3], 1):
        print(f"\n#{rank}  Score: {stats['avg_score_per_game']:.2f}")
        print(f"     Params: {params}")
        print(f"     Moves/game: {stats['avg_moves_per_game']:.4f}, "
              f"Dead rate: {stats['dead_board_rate']:.4f}")

    # Best params
    best_params, best_stats = results[0]
    print("\n" + "=" * 70)
    print("🥇  BEST PARAMETERS (天神级权重)")
    print("=" * 70)
    print(json.dumps(best_params, indent=2, ensure_ascii=False))
    print(f"\nBest avg_score_per_game: {best_stats['avg_score_per_game']:.2f}")

    # Compare with defaults
    default_stats = run_benchmark(
        episodes=EPISODES_PER_COMBO,
        weight_5=1000,
        weight_t=500,
        weight_4=300,
        weight_3=100,
        bottom_weight_multiplier=10,
    )
    improvement = best_stats["avg_score_per_game"] - default_stats["avg_score_per_game"]
    pct = (improvement / default_stats["avg_score_per_game"]) * 100
    print(f"\nDefault avg_score_per_game: {default_stats['avg_score_per_game']:.2f}")
    print(f"Improvement: {improvement:.2f} ({pct:+.1f}%)")

    # Self-modify logic_solver.py
    update_logic_solver_defaults(best_params)

    print("\n✅ Auto-tuning complete. logic_solver.py has been updated.")


if __name__ == "__main__":
    main()