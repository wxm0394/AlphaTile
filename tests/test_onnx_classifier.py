"""Offline unit tests for pluggable ONNX tile classifier, special/obstacle solver, and training utils."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from config_loader import normalize_config
from logic_solver import LogicSolver
from tile_classifier import (
    OnnxTileClassifier,
    is_bomb_special,
    is_line_special,
    is_obstacle,
    is_rainbow,
    is_special,
    tile_color,
    tile_label_name,
)
from train_tile_classifier import (
    init_dataset_skeleton,
    preprocess_tile,
    scan_dataset,
    split_stratified,
)
from vision_engine import VisionEngine


# ---------------------------------------------------------------------------
# 1. Tile taxonomy & config
# ---------------------------------------------------------------------------


def test_tile_taxonomy_helpers() -> None:
    assert tile_color(3) == 3
    assert tile_color(13) == 3 and is_line_special(13) and is_special(13)
    assert tile_color(24) == 4 and is_bomb_special(24) and is_special(24)
    assert tile_color(30) == 0 and is_rainbow(30) and is_special(30)
    assert tile_color(91) == 0 and is_obstacle(91) and not is_special(91)

    assert tile_label_name(1) == "1"
    assert tile_label_name(12) == "L2"
    assert tile_label_name(25) == "B5"
    assert tile_label_name(30) == "W"
    assert tile_label_name(91) == "X"


def test_config_validates_classifier_backend() -> None:
    cfg = normalize_config({"vision": {"classifier_backend": "onnx", "onnx_confidence_threshold": 0.8}})
    assert cfg["vision"]["classifier_backend"] == "onnx"
    assert cfg["vision"]["onnx_confidence_threshold"] == pytest.approx(0.8)

    with pytest.raises(ValueError, match="classifier_backend"):
        normalize_config({"vision": {"classifier_backend": "bad_backend"}})


# ---------------------------------------------------------------------------
# 2. OnnxTileClassifier batched inference & VisionEngine integration
# ---------------------------------------------------------------------------


def test_onnx_classifier_reads_meta_and_runs_batched_inference(tmp_path: Path) -> None:
    meta_path = tmp_path / "tile_classifier.meta.json"
    class_ids = [0, 1, 2, 11, 30, 91]
    meta_path.write_text(
        json.dumps(
            {
                "class_ids": class_ids,
                "input_size": 32,
                "center_crop_ratio": 0.8,
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
            }
        ),
        encoding="utf-8",
    )

    seen_shapes: list[tuple[int, ...]] = []

    def fake_inference(batch: np.ndarray) -> np.ndarray:
        seen_shapes.append(batch.shape)
        # 4 tiles -> predict [11 (line special), 30 (rainbow), 91 (ice obstacle), low-conf -> 0]
        return np.array(
            [
                [-5.0, -5.0, -5.0, 8.0, -5.0, -5.0],  # idx 3 -> class 11
                [-5.0, -5.0, -5.0, -5.0, 8.0, -5.0],  # idx 4 -> class 30
                [-5.0, -5.0, -5.0, -5.0, -5.0, 8.0],  # idx 5 -> class 91
                [0.1, 0.1, 0.2, 0.1, 0.1, 0.1],       # low confidence -> 0
            ],
            dtype=np.float32,
        )

    clf = OnnxTileClassifier(
        labels_path=meta_path,
        confidence_threshold=0.75,
        inference_fn=fake_inference,
    )
    assert clf.input_size == 32
    assert clf.center_crop_ratio == pytest.approx(0.8)

    tile = np.full((50, 50, 3), 120, dtype=np.uint8)
    grid = [[tile, tile], [tile, tile]]
    matrix = clf.predict_board(grid)

    # Single batched call for all 4 tiles
    assert seen_shapes == [(4, 3, 32, 32)]
    assert matrix == [[11, 30], [91, 0]]


def test_onnx_classifier_std_zero_raises_value_error(tmp_path: Path) -> None:
    """std containing 0 must be rejected during metadata load (division-by-zero guard)."""
    meta_path = tmp_path / "tile_classifier.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "class_ids": [0, 1, 2],
                "input_size": 32,
                "center_crop_ratio": 0.8,
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.0, 0.5],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="std"):
        OnnxTileClassifier(
            labels_path=meta_path,
            inference_fn=lambda b: np.zeros((len(b), 3), dtype=np.float32),
        )


def test_onnx_classifier_class_ids_mismatch_raises_value_error() -> None:
    """class_ids length not matching model output classes must raise, not silently remap."""
    clf = OnnxTileClassifier(
        class_ids=[0, 1, 2],  # 3 ids
        input_size=24,
        inference_fn=lambda b: np.zeros((len(b), 4), dtype=np.float32),  # 4 outputs
    )
    tile = np.full((24, 24, 3), 120, dtype=np.uint8)
    with pytest.raises(ValueError, match="class_ids"):
        clf.predict_batch([tile])


def test_onnx_classifier_normalized_probs_not_double_softmaxed() -> None:
    """Already-normalized probability outputs must not be softmaxed a second time."""
    clf = OnnxTileClassifier(
        class_ids=[0, 1, 2],
        input_size=24,
        inference_fn=lambda b: np.tile(
            np.array([[0.7, 0.2, 0.1]], dtype=np.float32), (len(b), 1)
        ),
    )
    tile = np.full((24, 24, 3), 120, dtype=np.uint8)
    results = clf.predict_batch([tile])
    # argmax stays class 0 and confidence stays ~0.7 (not re-softmaxed).
    assert results[0][0] == 0
    assert results[0][1] == pytest.approx(0.7, abs=1e-3)


def test_vision_engine_auto_fallback_and_injected_onnx() -> None:
    # Auto falls back to HSV when onnx model file does not exist
    ve_auto = VisionEngine(
        {
            "vision": {
                "classifier_backend": "auto",
                "onnx_model_path": "models/nonexistent_model.onnx",
            }
        }
    )
    assert ve_auto.active_classifier_backend == "hsv"

    # Explicit onnx raises FileNotFoundError when missing
    with pytest.raises(FileNotFoundError):
        VisionEngine(
            {
                "vision": {
                    "classifier_backend": "onnx",
                    "onnx_model_path": "models/nonexistent_model.onnx",
                }
            }
        )

    # Custom injected ONNX classifier plugs directly into VisionEngine
    clf = OnnxTileClassifier(
        class_ids=[1, 30, 91],
        input_size=24,
        inference_fn=lambda b: np.tile(np.array([[0.0, 9.0, 0.0]], dtype=np.float32), (len(b), 1)),
    )
    ve_onnx = VisionEngine(
        {"board": {"grid_rows": 2, "grid_cols": 2, "board_top_left": [0, 0], "board_bottom_right": [80, 80]}},
        classifier=clf,
    )
    assert ve_onnx.active_classifier_backend == "onnx"
    frame = np.zeros((80, 80, 3), dtype=np.uint8)
    tiles = ve_onnx.split_grid(ve_onnx.extract_board(frame))
    assert ve_onnx.predict_board(tiles) == [[30, 30], [30, 30]]


# ---------------------------------------------------------------------------
# 3. LogicSolver special tiles & obstacles
# ---------------------------------------------------------------------------


def test_solver_obstacles_cannot_be_swapped() -> None:
    # Even if swapping 91 (ice) would align 1s, obstacles are immovable
    board = [
        [1, 1, 91, 1],
        [2, 3, 4, 5],
        [3, 4, 5, 2],
        [4, 5, 2, 3],
    ]
    assert LogicSolver().find_best_move(board) is None


def test_solver_colored_special_matches_same_base_color_with_bonus() -> None:
    # 11 is line-special of color 1; swapping (0,2)<->(0,3) matches [1, 1, 11]
    board = [
        [1, 1, 2, 11],
        [3, 4, 5, 6],
        [4, 5, 6, 3],
        [5, 6, 3, 4],
    ]
    solver = LogicSolver()
    assert solver.find_best_move(board) == ((0, 2), (0, 3))
    score = LogicSolver._simulate_and_score(np.array(board, dtype=int), ((0, 2), (0, 3)))
    # Base 3-match (100) + special trigger bonus (250) + row0 weight (0) = 350
    assert score == 350


def test_solver_prioritizes_special_combos_over_normal_matches() -> None:
    # Row 0 has a 3-match option, while (2,1)=30 (rainbow) & (2,2)=11 (line special) is a +2200 combo!
    board = [
        [1, 1, 2, 1],
        [3, 4, 5, 6],
        [4, 30, 11, 3],
        [5, 6, 3, 4],
    ]
    assert LogicSolver().find_best_move(board) == ((2, 1), (2, 2))

    # Rainbow + Rainbow (+3000) beats Rainbow + Line (+2200)
    board[2][0] = 30
    assert LogicSolver().find_best_move(board) == ((2, 0), (2, 1))


# ---------------------------------------------------------------------------
# 4. Training script dataset utilities
# ---------------------------------------------------------------------------


def test_train_script_dataset_skeleton_scan_and_preprocess(tmp_path: Path) -> None:
    data_dir = tmp_path / "dataset"
    created = init_dataset_skeleton(data_dir)
    assert len(created) >= 20
    assert (data_dir / "README.md").is_file()
    assert (data_dir / "11").is_dir()
    assert (data_dir / "30").is_dir()
    assert (data_dir / "91").is_dir()

    # Populate 2 classes with synthetic PNGs and verify scan + stratified split + preprocess
    img1 = np.full((60, 60, 3), (20, 20, 220), dtype=np.uint8)
    img2 = np.full((60, 60, 3), (220, 20, 20), dtype=np.uint8)
    for i in range(5):
        cv2.imwrite(str(data_dir / "1" / f"a{i}.png"), img1)
        cv2.imwrite(str(data_dir / "91" / f"b{i}.png"), img2)

    class_ids, samples = scan_dataset(data_dir)
    assert class_ids == [1, 91]
    assert len(samples) == 10

    train_items, val_items = split_stratified(samples, val_ratio=0.2, seed=42)
    assert len(train_items) == 8
    assert len(val_items) == 2

    tensor = preprocess_tile(img1, input_size=48, crop_ratio=0.85, augment=True)
    assert tensor.shape == (3, 48, 48)
    assert tensor.dtype == np.float32
