"""YOLOv8-backed tile classifier for a configurable match-three board.

Use an exported Ultralytics TensorRT ``.engine`` file for GPU inference, or a
``.pt`` model during development. TensorRT/INT8 conversion and calibration are
performed at export time, not by this runtime class.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class QuantizedVisionEngine:
    """VisionEngine-compatible YOLOv8 classifier for board tiles.

    Configure ``vision.model_path`` (or top-level ``model_path``) to an
    Ultralytics-compatible ``.engine`` or ``.pt`` model. A classification model
    is preferred. A detection model is also supported when each tile crop
    contains a detectable object; its highest-confidence box supplies the
    class ID. Unknown/low-confidence cells map to 0.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._model: Any | None = None
        self._confidence_threshold = 0.5
        self._center_ratio = 0.6
        self._imgsz = 224
        self.update_config(config)

        vision_cfg = config.get("vision", {})
        model_value = vision_cfg.get(
            "model_path", config.get("model_path", "models/tiles.engine")
        )
        self.model_path = Path(model_value)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"YOLO model not found: {self.model_path}. Set vision.model_path "
                "to an exported .engine file or a development .pt model."
            )

        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "YOLO inference requires ultralytics. Install it in the runtime "
                "environment; TensorRT .engine files also require compatible "
                "TensorRT/CUDA libraries."
            ) from exc

        self._model = YOLO(str(self.model_path))
        print(
            f"[QuantizedVisionEngine] Loaded {self.model_path} "
            f"({self.rows}x{self.cols}, confidence>={self._confidence_threshold})"
        )

    @staticmethod
    def _point(value: Any, name: str) -> tuple[int, int]:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"{name} must be a two-element [x, y] coordinate")
        return int(value[0]), int(value[1])

    def update_config(self, config: dict[str, Any]) -> None:
        """Update grid geometry and vision inference settings."""
        board = config.get("board", {})
        self.top_left = self._point(
            board.get("board_top_left", [10, 540]), "board_top_left"
        )
        self.bottom_right = self._point(
            board.get("board_bottom_right", [710, 1350]), "board_bottom_right"
        )
        self.rows = int(board.get("grid_rows", 9))
        self.cols = int(board.get("grid_cols", 7))
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("grid_rows and grid_cols must be positive integers")
        if (self.bottom_right[0] <= self.top_left[0]
                or self.bottom_right[1] <= self.top_left[1]):
            raise ValueError("board_bottom_right must be right and below board_top_left")

        self._cell_width = (self.bottom_right[0] - self.top_left[0]) / self.cols
        self._cell_height = (self.bottom_right[1] - self.top_left[1]) / self.rows
        vision_cfg = config.get("vision", {})
        self._confidence_threshold = float(
            vision_cfg.get("confidence_threshold", vision_cfg.get("match_threshold", 0.5))
        )
        self._center_ratio = float(vision_cfg.get("center_crop_ratio", 0.6))
        self._imgsz = int(vision_cfg.get("imgsz", 224))
        if not 0.0 <= self._confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if not 0.0 < self._center_ratio <= 1.0:
            raise ValueError("center_crop_ratio must be in (0, 1]")

    def _clamped_roi(self, frame: np.ndarray) -> tuple[int, int, int, int]:
        if frame.ndim < 2:
            raise ValueError(f"Expected an image frame, got shape {frame.shape}")
        height, width = frame.shape[:2]
        x1 = min(max(self.top_left[0], 0), width)
        y1 = min(max(self.top_left[1], 0), height)
        x2 = min(max(self.bottom_right[0], 0), width)
        y2 = min(max(self.bottom_right[1], 0), height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"Board ROI {(x1, y1, x2, y2)} is empty/outside frame {width}x{height}"
            )
        return x1, y1, x2, y2

    def extract_board(self, frame: np.ndarray) -> np.ndarray:
        """Crop and return the configured board ROI from a BGR frame."""
        x1, y1, x2, y2 = self._clamped_roi(frame)
        return frame[y1:y2, x1:x2].copy()

    def draw_debug_grid(self, frame: np.ndarray) -> np.ndarray:
        """Return a copy of the frame with the configured board grid drawn."""
        if frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError(f"Expected a color BGR frame, got shape {frame.shape}")
        output = frame.copy()
        x1, y1, x2, y2 = self._clamped_roi(frame)
        cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 2)
        for col in range(1, self.cols):
            x = x1 + col * (x2 - x1) // self.cols
            cv2.line(output, (x, y1), (x, y2 - 1), (0, 0, 255), 1)
        for row in range(1, self.rows):
            y = y1 + row * (y2 - y1) // self.rows
            cv2.line(output, (x1, y), (x2 - 1, y), (0, 0, 255), 1)
        return output

    def split_grid(self, board_image: np.ndarray) -> list[list[np.ndarray]]:
        """Split a board ROI into row-major BGR cell crops."""
        if board_image.ndim < 2:
            raise ValueError(f"Expected a board image, got shape {board_image.shape}")
        height, width = board_image.shape[:2]
        if height < self.rows or width < self.cols:
            raise ValueError(
                f"Board image ({width}x{height}) is too small for {self.rows}x{self.cols}"
            )
        x_edges = [(col * width) // self.cols for col in range(self.cols + 1)]
        y_edges = [(row * height) // self.rows for row in range(self.rows + 1)]
        return [
            [board_image[y_edges[r]:y_edges[r + 1], x_edges[c]:x_edges[c + 1]].copy()
             for c in range(self.cols)]
            for r in range(self.rows)
        ]

    @staticmethod
    def _center_crop(image: np.ndarray, ratio: float) -> np.ndarray:
        """Crop the central portion of a tile to reduce border interference."""
        height, width = image.shape[:2]
        crop_h = max(1, int(height * ratio))
        crop_w = max(1, int(width * ratio))
        y1 = (height - crop_h) // 2
        x1 = (width - crop_w) // 2
        return image[y1:y1 + crop_h, x1:x1 + crop_w]

    def _classify_tile(self, tile: np.ndarray) -> int:
        """Run one model inference and return a 1-based tile class, or 0."""
        if self._model is None:
            raise RuntimeError("YOLO model has not been loaded")
        crop = self._center_crop(tile, self._center_ratio)
        results = self._model.predict(
            source=crop,
            imgsz=self._imgsz,
            conf=self._confidence_threshold,
            verbose=False,
        )
        if not results:
            return 0
        result = results[0]

        # Ultralytics classification head: probabilities over classes.
        probs = getattr(result, "probs", None)
        if probs is not None:
            scores = probs.data.detach().cpu().numpy()
            if scores.size == 0:
                return 0
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])
        else:
            # Detection head: choose the highest-confidence detection in the tile.
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                return 0
            confidences = boxes.conf.detach().cpu().numpy()
            best = int(np.argmax(confidences))
            confidence = float(confidences[best])
            class_id = int(boxes.cls[best].item())

        if confidence < self._confidence_threshold:
            return 0
        # LogicSolver uses 0 as unknown/empty and positive IDs for tile classes.
        return class_id + 1

    def predict_board(self, tiles: list[list[np.ndarray]]) -> list[list[int]]:
        """Classify grid cells and return an integer matrix, with 0 for unknowns."""
        if len(tiles) != self.rows or any(len(row) != self.cols for row in tiles):
            raise ValueError(
                f"Expected a {self.rows}x{self.cols} tile grid; received "
                f"{len(tiles)} rows"
            )
        return [[self._classify_tile(tile) for tile in row] for row in tiles]

    def grid_to_screen(self, row: int, col: int) -> tuple[int, int]:
        """Return the screen-space center of a grid cell."""
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError(
                f"Grid coordinates out of bounds: row={row}, col={col}; "
                f"grid is {self.rows}x{self.cols}"
            )
        x = int(self.top_left[0] + (col + 0.5) * self._cell_width)
        y = int(self.top_left[1] + (row + 0.5) * self._cell_height)
        return x, y

    def draw_board_matrix(
        self, frame: np.ndarray, matrix: list[list[int]]
    ) -> np.ndarray:
        """Overlay predicted class IDs on board cell centers."""
        output = self.draw_debug_grid(frame)
        for row_idx, row in enumerate(matrix):
            for col_idx, class_id in enumerate(row):
                x, y = self.grid_to_screen(row_idx, col_idx)
                cv2.putText(
                    output, str(class_id), (x - 8, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA,
                )
                cv2.putText(
                    output, str(class_id), (x - 8, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
                )
        return output

    def to_matrix(self, frame: np.ndarray) -> list[list[int]]:
        """Full-frame convenience method: crop, split, and classify the board."""
        return self.predict_board(self.split_grid(self.extract_board(frame)))


def create_quantized_vision_engine(
    config: dict[str, Any],
) -> QuantizedVisionEngine:
    """Construct a quantized vision engine from the application's config."""
    return QuantizedVisionEngine(config)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Benchmark YOLO board inference")
    parser.add_argument("--config", default="config.json", help="Application JSON config")
    parser.add_argument("--image", required=True, help="Board screenshot path")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup inference count")
    parser.add_argument("--runs", type=int, default=20, help="Measured inference count")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as config_file:
        app_config = json.load(config_file)
    engine = QuantizedVisionEngine(app_config)
    frame = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if frame is None:
        raise SystemExit(f"Could not read image: {args.image}")

    for _ in range(max(0, args.warmup)):
        engine.to_matrix(frame)
    durations = []
    matrix = None
    for _ in range(max(1, args.runs)):
        started = time.perf_counter()
        matrix = engine.to_matrix(frame)
        durations.append(time.perf_counter() - started)
    print(f"Board matrix ({engine.rows}x{engine.cols}): {matrix}")
    print(
        f"Inference: mean={np.mean(durations) * 1000:.2f} ms, "
        f"min={np.min(durations) * 1000:.2f} ms, "
        f"runs={len(durations)}"
    )
    print("Note: timings include 63 per-cell model calls for a 9x7 board.")
    print("For deployment, export a TensorRT engine with Ultralytics on the target GPU.")

    # Example export commands (run separately in an Ultralytics environment):
    # from ultralytics import YOLO
    # model = YOLO("tiles.pt")
    # model.export(format="engine", int8=True, data="calibration.yaml", imgsz=224)
