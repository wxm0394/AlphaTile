"""Deterministic, offline match-three environment."""
from __future__ import annotations

import copy

import numpy as np

import simulator as physics

ROWS, COLS = physics.ROWS, physics.COLS
ACTIONS = tuple(
    [((r, c), (r, c + 1)) for r in range(ROWS) for c in range(COLS - 1)]
    + [((r, c), (r + 1, c)) for r in range(ROWS - 1) for c in range(COLS)]
)
ACTION_COUNT = len(ACTIONS)
ACTION_INDEX = {move: i for i, move in enumerate(ACTIONS)}


def _matched_at(board, r, c):
    value = board[r, c]
    if value <= 0:
        return False
    horizontal = 1
    for direction in (-1, 1):
        x = c + direction
        while 0 <= x < COLS and board[r, x] == value:
            horizontal += 1
            x += direction
    vertical = 1
    for direction in (-1, 1):
        y = r + direction
        while 0 <= y < ROWS and board[y, c] == value:
            vertical += 1
            y += direction
    return horizontal >= 3 or vertical >= 3


def legal_action_mask(board):
    """Legal swaps for a stable board. Does not modify the input."""
    board = np.asarray(board)
    if board.shape != (ROWS, COLS):
        raise ValueError("Invalid board shape")
    work = board.copy()
    mask = np.zeros(ACTION_COUNT, dtype=bool)
    for i, ((r, c), (s, d)) in enumerate(ACTIONS):
        a, b = work[r, c], work[s, d]
        if a <= 0 or b <= 0 or a == b:
            continue
        work[r, c], work[s, d] = b, a
        mask[i] = _matched_at(work, r, c) or _matched_at(work, s, d)
        work[r, c], work[s, d] = a, b
    return mask


def encode(board):
    # Channel 0 empty, 1..6 colors, 7 obstacle.
    board = np.asarray(board)
    if board.shape != (ROWS, COLS) or np.any((board < -1) | (board > 6)):
        raise ValueError("Invalid board")
    indices = np.where(board == physics.CRATE, 7, board)
    return np.eye(8, dtype=np.float32)[indices].transpose(2, 0, 1).copy()


class Match3Env:
    def __init__(self, max_steps=50, seed=None):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.board = None
        self.steps = 0
        self.done = True

    def _info(self):
        return {"legal_action_mask": legal_action_mask(self.board)}

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        while True:
            board = np.zeros((ROWS, COLS), dtype=int)
            for r in range(ROWS):
                for c in range(COLS):
                    choices = [v for v in range(1, 7)
                               if not (c >= 2 and board[r, c-1] == board[r, c-2] == v)
                               and not (r >= 2 and board[r-1, c] == board[r-2, c] == v)]
                    board[r, c] = self.rng.choice(choices)
            mask = legal_action_mask(board)
            if mask.any():
                break
        self.board = board
        self.steps = 0
        self.done = False
        return encode(board), {"legal_action_mask": mask}

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset the environment before stepping")
        if not isinstance(action, (int, np.integer)) or isinstance(action, bool):
            raise ValueError("Action must be an integer")
        if not 0 <= action < ACTION_COUNT or not legal_action_mask(self.board)[action]:
            raise ValueError("Illegal action")
        (r, c), (s, d) = ACTIONS[action]
        swapped = physics._perform_swap(self.board, r, c, s, d)
        result = physics.simulate_cascade(swapped, max_steps=100, rng=self.rng)
        if physics._find_matches(result["final_board"])["cells"]:
            raise RuntimeError("Cascade limit exceeded")
        self.board = result["final_board"]
        self.steps += 1
        mask = legal_action_mask(self.board)
        terminated = not bool(mask.any())
        truncated = self.steps >= self.max_steps and not terminated
        self.done = terminated or truncated
        score = int(result["total_score"])
        return encode(self.board), score / 1000.0, terminated, truncated, {
            "legal_action_mask": mask, "raw_score": score
        }

    def state_dict(self):
        return {"board": None if self.board is None else self.board.copy(),
                "steps": self.steps, "done": self.done, "max_steps": self.max_steps,
                "rng": copy.deepcopy(self.rng.bit_generator.state)}

    def load_state_dict(self, state):
        if state["max_steps"] != self.max_steps:
            raise ValueError("Environment step limit mismatch")
        self.board = None if state["board"] is None else state["board"].copy()
        self.steps = state["steps"]
        self.done = state["done"]
        self.rng.bit_generator.state = copy.deepcopy(state["rng"])
