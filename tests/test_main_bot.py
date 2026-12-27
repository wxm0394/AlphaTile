"""Offline unit tests for BotLoop in main_bot.py."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pytest

from logic_solver import LogicSolver
from main_bot import BotLoop


class MockController:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self.received_fps: float | None = None
        self.received_backend: str | None = None
        self.swipes: list[tuple[int, int, int, int, int]] = []
        self.taps: list[tuple[int, int]] = []
        self.backs: int = 0
        self.stopped = False

    def iter_video_frames(
        self,
        fps: float = 10.0,
        backend: str | None = None,
    ) -> Iterator[np.ndarray]:
        self.received_fps = fps
        self.received_backend = backend
        yield from self._frames

    def stop_video_stream(self) -> None:
        self.stopped = True

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int = 120) -> None:
        self.swipes.append((x1, y1, x2, y2, duration))

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))

    def press_back(self) -> None:
        self.backs += 1


class MockVision:
    def __init__(self, matrices: list[list[list[int]]]) -> None:
        self._matrices = list(matrices)
        self.debug_saves: list[Path] = []

    def extract_board(self, frame: np.ndarray) -> np.ndarray:
        return frame

    def split_grid(self, board: np.ndarray) -> list[list[np.ndarray]]:
        return [[board]]

    def predict_board(self, _tiles: list[list[np.ndarray]]) -> list[list[int]]:
        return self._matrices.pop(0)

    def grid_to_screen(self, row: int, col: int) -> tuple[int, int]:
        return col * 100 + 50, row * 100 + 50

    def save_debug_image(
        self,
        _frame: np.ndarray,
        _matrix: list[list[int]],
        output_path: str | Path,
    ) -> None:
        self.debug_saves.append(Path(output_path))


def test_bot_loop_propagates_fps_and_bans_unchanged_moves(tmp_path: Path) -> None:
    board = [
        [1, 1, 2, 1],
        [3, 4, 5, 6],
        [4, 5, 6, 3],
        [2, 2, 3, 2],
    ]
    frames = [np.zeros((10, 10, 3), dtype=np.uint8) for _ in range(2)]
    controller = MockController(frames)
    vision = MockVision([board, board])

    bot = BotLoop(
        config={
            "stabilizer": {"enabled": False},
            "ui": {"ocr_enabled": False},
            "timing": {
                "coordinate_jitter_px": 0,
                "post_swipe_wait_sec": [0.0, 0.0],
                "dead_board_wait_sec": 0.0,
                "invalid_board_wait_sec": 0.0,
            },
            "debug": {"enabled": True, "save_dir": str(tmp_path / "dbg")},
        },
        controller=controller,
        vision=vision,  # type: ignore[arg-type]
        solver=LogicSolver(search_depth=1),
        load_templates=False,
    )

    bot.run(fps=7.5, backend="adb")

    assert controller.received_fps == pytest.approx(7.5)
    assert controller.received_backend == "adb"
    assert controller.stopped is True
    assert bot.stats["moves_executed"] == 2
    assert ((3, 2), (3, 3)) in bot.banned_moves
    assert bot.last_move == ((0, 2), (0, 3))
    assert vision.debug_saves == [tmp_path / "dbg" / "hallucination_check.png"]


def test_bot_loop_respects_debug_disabled(tmp_path: Path) -> None:
    board = [
        [1, 1, 2, 1],
        [3, 4, 5, 6],
        [4, 5, 6, 3],
        [5, 6, 3, 4],
    ]
    frames = [np.zeros((10, 10, 3), dtype=np.uint8) for _ in range(2)]
    controller = MockController(frames)
    vision = MockVision([board, board])

    bot = BotLoop(
        config={
            "stabilizer": {"enabled": False},
            "ui": {"ocr_enabled": False},
            "timing": {
                "coordinate_jitter_px": 0,
                "post_swipe_wait_sec": [0.0, 0.0],
                "dead_board_wait_sec": 0.0,
                "invalid_board_wait_sec": 0.0,
            },
            "debug": {"enabled": False, "save_dir": str(tmp_path / "should_not_exist")},
        },
        controller=controller,
        vision=vision,  # type: ignore[arg-type]
        solver=LogicSolver(),
        load_templates=False,
    )

    bot.run(fps=5.0)
    assert vision.debug_saves == []
    assert not (tmp_path / "should_not_exist").exists()
