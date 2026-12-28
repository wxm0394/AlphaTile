"""Offline unit tests for VisionEngine using synthetic BGR images."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_engine import VisionEngine


def _make_color_tile(bgr: tuple[int, int, int], size: tuple[int, int] = (40, 40)) -> np.ndarray:
    tile = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    tile[:, :] = bgr
    return tile


def test_vision_engine_reads_unified_config() -> None:
    engine = VisionEngine(
        {
            "board": {
                "grid_rows": 3,
                "grid_cols": 4,
                "board_top_left": [10, 20],
                "board_bottom_right": [170, 140],
            },
            "templates": {"match_threshold": 0.72},
            "vision": {"center_crop_ratio": 0.55},
        }
    )
    assert engine.match_threshold == pytest.approx(0.72)
    assert engine.center_ratio == pytest.approx(0.55)
    assert engine.grid_to_screen(0, 0) == (30, 40)
    assert engine.grid_to_screen(2, 3) == (150, 120)


def test_extract_split_and_predict_synthetic_board(tmp_path: Path) -> None:
    # Distinct hues in BGR: red, green, blue
    palette = {
        1: (20, 20, 230),   # red
        2: (20, 220, 20),   # green
        3: (230, 30, 20),   # blue
    }
    templates_dir = tmp_path / "templates"
    for class_id, bgr in palette.items():
        cdir = templates_dir / str(class_id)
        cdir.mkdir(parents=True)
        cv2.imwrite(str(cdir / f"t{class_id}.png"), _make_color_tile(bgr))

    expected = [
        [1, 2, 3],
        [3, 1, 2],
    ]
    # Build synthetic 200x200 frame with 2x3 board at [20, 40] -> [140, 120] (cell 40x40)
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    for r in range(2):
        for c in range(3):
            y1 = 40 + r * 40
            x1 = 20 + c * 40
            frame[y1 : y1 + 40, x1 : x1 + 40] = palette[expected[r][c]]

    engine = VisionEngine(
        {
            "board": {
                "grid_rows": 2,
                "grid_cols": 3,
                "board_top_left": [20, 40],
                "board_bottom_right": [140, 120],
            },
            "vision": {"match_threshold": 0.80, "center_crop_ratio": 0.60},
        }
    )
    engine.load_templates(templates_dir)

    board = engine.extract_board(frame)
    assert board.shape == (80, 120, 3)
    tiles = engine.split_grid(board)
    assert len(tiles) == 2 and len(tiles[0]) == 3
    matrix = engine.predict_board(tiles)
    assert matrix == expected

    # Save debug image and verify output file exists
    debug_out = tmp_path / "debug" / "check.png"
    engine.save_debug_image(frame, matrix, debug_out)
    assert debug_out.is_file()


def test_grid_to_screen_out_of_bounds_raises() -> None:
    engine = VisionEngine({"board": {"grid_rows": 2, "grid_cols": 2}})
    with pytest.raises(ValueError, match="out of bounds"):
        engine.grid_to_screen(2, 0)


def test_update_config_failure_does_not_pollute_original_state() -> None:
    """A failing update_config must leave geometry, vision params, and classifier untouched."""
    engine = VisionEngine(
        {
            "board": {
                "grid_rows": 3,
                "grid_cols": 4,
                "board_top_left": [10, 20],
                "board_bottom_right": [170, 140],
            },
            "vision": {"match_threshold": 0.72, "center_crop_ratio": 0.55},
        }
    )
    # Snapshot the original state before the failing update.
    orig_top_left = engine.top_left
    orig_bottom_right = engine.bottom_right
    orig_rows = engine.rows
    orig_cols = engine.cols
    orig_match = engine.match_threshold
    orig_center = engine.center_ratio
    orig_classifier = engine.classifier

    # Switching to onnx with a missing model path must raise during classifier build.
    with pytest.raises(FileNotFoundError, match="ONNX model file not found"):
        engine.update_config(
            {
                "board": {
                    "grid_rows": 5,
                    "grid_cols": 5,
                    "board_top_left": [0, 0],
                    "board_bottom_right": [200, 200],
                },
                "vision": {
                    "classifier_backend": "onnx",
                    "onnx_model_path": "models/missing.onnx",
                },
            }
        )

    # Original state must be fully preserved (atomic update).
    assert engine.top_left == orig_top_left
    assert engine.bottom_right == orig_bottom_right
    assert engine.rows == orig_rows
    assert engine.cols == orig_cols
    assert engine.match_threshold == pytest.approx(orig_match)
    assert engine.center_ratio == pytest.approx(orig_center)
    assert engine.classifier is orig_classifier
