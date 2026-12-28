"""Board ROI extraction, grid geometry, and pluggable tile classification (HSV / ONNX)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config_loader import normalize_config
from tile_classifier import (
    HsvTemplateClassifier,
    OnnxTileClassifier,
    TileClassifier,
    center_crop,
    compute_hsv_hist,
    tile_label_name,
)


class VisionEngine:
    """Crop and split a configured rectangular board from OpenCV BGR frames,
    and classify tiles via either HSV histogram templates or an ONNX model.
    """

    def __init__(
        self,
        config: dict[str, Any],
        *,
        classifier: TileClassifier | None = None,
    ) -> None:
        self._match_threshold: float = 0.6
        self._center_ratio: float = 0.6
        self._classifier_backend: str = "auto"
        self._onnx_model_path: str = "models/tile_classifier.onnx"
        self._onnx_labels_path: str = ""
        self._onnx_confidence_threshold: float = 0.75
        self._custom_classifier: TileClassifier | None = classifier
        self._classifier: TileClassifier = HsvTemplateClassifier()
        self.update_config(config)

    def _build_classifier(
        self,
        *,
        backend: str,
        onnx_model_path: str,
        onnx_labels_path: str,
        onnx_confidence_threshold: float,
        match_threshold: float,
        center_crop_ratio: float,
    ) -> TileClassifier:
        if self._custom_classifier is not None:
            return self._custom_classifier

        model_path = Path(onnx_model_path) if onnx_model_path else None

        if backend == "onnx":
            if model_path is None:
                raise ValueError("vision.onnx_model_path must be set when classifier_backend='onnx'")
            return OnnxTileClassifier(
                model_path=model_path,
                labels_path=onnx_labels_path or None,
                confidence_threshold=onnx_confidence_threshold,
            )

        if backend == "auto" and model_path is not None and model_path.is_file():
            try:
                return OnnxTileClassifier(
                    model_path=model_path,
                    labels_path=onnx_labels_path or None,
                    confidence_threshold=onnx_confidence_threshold,
                )
            except Exception as exc:
                print(
                    f"[VisionEngine] Failed to load ONNX model ({exc}); "
                    "falling back to HSV template classifier."
                )

        return HsvTemplateClassifier(
            match_threshold=match_threshold,
            center_crop_ratio=center_crop_ratio,
        )

    def update_config(self, config: dict[str, Any]) -> None:
        """Atomically replace configuration after validating geometry and classifier."""
        normalized = normalize_config(config)
        board = normalized["board"]
        top_left = (board["board_top_left"][0], board["board_top_left"][1])
        bottom_right = (board["board_bottom_right"][0], board["board_bottom_right"][1])
        rows = int(board["grid_rows"])
        cols = int(board["grid_cols"])
        cell_width = (bottom_right[0] - top_left[0]) / cols
        cell_height = (bottom_right[1] - top_left[1]) / rows

        vision_cfg = normalized["vision"]
        match_threshold = float(vision_cfg["match_threshold"])
        center_ratio = float(vision_cfg["center_crop_ratio"])
        classifier_backend = str(vision_cfg["classifier_backend"])
        onnx_model_path = str(vision_cfg["onnx_model_path"])
        onnx_labels_path = str(vision_cfg["onnx_labels_path"])
        onnx_confidence_threshold = float(vision_cfg["onnx_confidence_threshold"])

        new_classifier = self._build_classifier(
            backend=classifier_backend,
            onnx_model_path=onnx_model_path,
            onnx_labels_path=onnx_labels_path,
            onnx_confidence_threshold=onnx_confidence_threshold,
            match_threshold=match_threshold,
            center_crop_ratio=center_ratio,
        )

        # Preserve already-loaded HSV histograms if staying on HSV backend
        prev_hists = (
            self._classifier.template_histograms
            if isinstance(self._classifier, HsvTemplateClassifier)
            else {}
        )
        if isinstance(new_classifier, HsvTemplateClassifier) and prev_hists:
            new_classifier.template_histograms = prev_hists

        self.top_left = top_left
        self.bottom_right = bottom_right
        self.rows = rows
        self.cols = cols
        self._cell_width = cell_width
        self._cell_height = cell_height
        self._match_threshold = match_threshold
        self._center_ratio = center_ratio
        self._classifier_backend = classifier_backend
        self._onnx_model_path = onnx_model_path
        self._onnx_labels_path = onnx_labels_path
        self._onnx_confidence_threshold = onnx_confidence_threshold
        self._classifier = new_classifier

    @property
    def classifier(self) -> TileClassifier:
        return self._classifier

    @property
    def active_classifier_backend(self) -> str:
        return self._classifier.backend_name

    @property
    def _template_histograms(self) -> dict[int, list[np.ndarray]]:
        if isinstance(self._classifier, HsvTemplateClassifier):
            return self._classifier.template_histograms
        return {}

    @property
    def match_threshold(self) -> float:
        return self._match_threshold

    @property
    def center_ratio(self) -> float:
        return self._center_ratio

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
                f"Board ROI is outside the frame or empty: {(x1, y1, x2, y2)}, "
                f"frame size is {width}x{height}"
            )
        return x1, y1, x2, y2

    def extract_board(self, frame: np.ndarray) -> np.ndarray:
        """Return a copy of the configured board ROI from a BGR frame."""
        x1, y1, x2, y2 = self._clamped_roi(frame)
        return frame[y1:y2, x1:x2].copy()

    def draw_debug_grid(self, frame: np.ndarray) -> np.ndarray:
        """Return a copy of ``frame`` with ROI and equal grid lines overlaid."""
        if frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError(f"Expected a color BGR frame, got shape {frame.shape}")
        output = frame.copy()
        x1, y1, x2, y2 = self._clamped_roi(frame)
        green = (0, 255, 0)
        red = (0, 0, 255)
        cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), green, 2)

        for col in range(1, self.cols):
            x = x1 + (col * (x2 - x1)) // self.cols
            cv2.line(output, (x, y1), (x, y2 - 1), red, 1)
        for row in range(1, self.rows):
            y = y1 + (row * (y2 - y1)) // self.rows
            cv2.line(output, (x1, y), (x2 - 1, y), red, 1)
        return output

    def split_grid(self, board_image: np.ndarray) -> list[list[np.ndarray]]:
        """Split a board image into rows x columns BGR tile crops."""
        if board_image.ndim < 2:
            raise ValueError(f"Expected a board image, got shape {board_image.shape}")
        height, width = board_image.shape[:2]
        if height < self.rows or width < self.cols:
            raise ValueError(
                f"Board image ({width}x{height}) is too small for "
                f"{self.rows}x{self.cols} grid"
            )
        x_edges = [(col * width) // self.cols for col in range(self.cols + 1)]
        y_edges = [(row * height) // self.rows for row in range(self.rows + 1)]
        return [
            [
                board_image[
                    y_edges[row] : y_edges[row + 1], x_edges[col] : x_edges[col + 1]
                ].copy()
                for col in range(self.cols)
            ]
            for row in range(self.rows)
        ]

    # ---------------------------------------------------------------------
    # Template loading & classification delegation
    # ---------------------------------------------------------------------

    @staticmethod
    def _center_crop(image: np.ndarray, ratio: float) -> np.ndarray:
        return center_crop(image, ratio)

    @staticmethod
    def _compute_hist(image: np.ndarray) -> np.ndarray:
        return compute_hsv_hist(image)

    def load_templates(self, template_dir: str | Path = "templates") -> None:
        """Load HSV templates when using the HSV backend (no-op for ONNX backend)."""
        if isinstance(self._classifier, HsvTemplateClassifier):
            self._classifier.load_templates(template_dir)

    def predict_board(self, tiles: list[list[np.ndarray]]) -> list[list[int]]:
        """Classify each tile using the active pluggable backend (HSV or ONNX)."""
        return self._classifier.predict_board(tiles)

    def draw_board_matrix(self, frame: np.ndarray, matrix: list[list[int]]) -> np.ndarray:
        """Overlay the predicted semantic class labels on the grid cells."""
        if frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError(f"Expected a color BGR frame, got shape {frame.shape}")
        output = frame.copy()
        x1, y1, x2, y2 = self._clamped_roi(frame)

        cell_w = (x2 - x1) / self.cols
        cell_h = (y2 - y1) / self.rows

        for row_idx, row in enumerate(matrix):
            for col_idx, val in enumerate(row):
                cx = int(x1 + (col_idx + 0.5) * cell_w)
                cy = int(y1 + (row_idx + 0.5) * cell_h)
                text = tile_label_name(val)
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                thickness = 1
                (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
                cv2.putText(
                    output,
                    text,
                    (cx - tw // 2, cy + th // 2),
                    font,
                    font_scale,
                    (255, 255, 255),
                    thickness + 2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    output,
                    text,
                    (cx - tw // 2, cy + th // 2),
                    font,
                    font_scale,
                    (0, 0, 0),
                    thickness,
                    cv2.LINE_AA,
                )
        return output

    def grid_to_screen(self, row: int, col: int) -> tuple[int, int]:
        """Convert grid (row, col) to physical screen pixel coordinates (X, Y)."""
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError(
                f"Grid coordinates ({row}, {col}) out of bounds for {self.rows}x{self.cols} board"
            )
        x = int(self.top_left[0] + (col + 0.5) * self._cell_width)
        y = int(self.top_left[1] + (row + 0.5) * self._cell_height)
        return x, y

    def save_debug_image(
        self,
        frame: np.ndarray,
        matrix: list[list[int]],
        output_path: str | Path = "debug_output/hallucination_check.png",
    ) -> None:
        """Save a debug image showing predicted semantic labels overlaid on the grid."""
        if frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError(f"Expected a color BGR frame, got shape {frame.shape}")

        output = frame.copy()
        x1, y1, x2, y2 = self._clamped_roi(frame)

        green = (0, 255, 0)
        cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), green, 2)
        for col in range(1, self.cols):
            x = x1 + (col * (x2 - x1)) // self.cols
            cv2.line(output, (x, y1), (x, y2 - 1), green, 1)
        for row in range(1, self.rows):
            y = y1 + (row * (y2 - y1)) // self.rows
            cv2.line(output, (x1, y), (x2 - 1, y), green, 1)

        cell_w = (x2 - x1) / self.cols
        cell_h = (y2 - y1) / self.rows
        red = (0, 0, 255)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2

        for row_idx, row in enumerate(matrix):
            for col_idx, val in enumerate(row):
                cx = int(x1 + (col_idx + 0.5) * cell_w)
                cy = int(y1 + (row_idx + 0.5) * cell_h)
                text = tile_label_name(val)
                (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
                cv2.putText(
                    output,
                    text,
                    (cx - tw // 2, cy + th // 2),
                    font,
                    font_scale,
                    (0, 0, 0),
                    thickness + 2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    output,
                    text,
                    (cx - tw // 2, cy + th // 2),
                    font,
                    font_scale,
                    red,
                    thickness,
                    cv2.LINE_AA,
                )

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), output)
        print(f"[VisionEngine] Debug image saved to {out_path}")
