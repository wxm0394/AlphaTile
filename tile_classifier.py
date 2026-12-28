"""Pluggable tile classifier backends (HSV histogram & ONNX Runtime) and tile taxonomy.

Standard AlphaTile class ID encoding:
- 0      : empty / unrecognized
- 1..6   : normal colored tiles (colors 1..6)
- 11..16 : line-blast special tiles (color = id % 10)
- 21..26 : bomb/area special tiles (color = id % 10)
- 30     : rainbow / wildcard special tile (matches any neighbor)
- 90..99 : immovable obstacles (90=generic, 91=ice, 92=crate, 93=cloud)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Tile taxonomy helpers
# ---------------------------------------------------------------------------

OBSTACLE_MIN_ID = 90
RAINBOW_TILE_ID = 30

DEFAULT_CLASS_DESCRIPTIONS: dict[int, str] = {
    0: "empty_or_unknown",
    1: "normal_1",
    2: "normal_2",
    3: "normal_3",
    4: "normal_4",
    5: "normal_5",
    6: "normal_6",
    11: "line_special_1",
    12: "line_special_2",
    13: "line_special_3",
    14: "line_special_4",
    15: "line_special_5",
    16: "line_special_6",
    21: "bomb_special_1",
    22: "bomb_special_2",
    23: "bomb_special_3",
    24: "bomb_special_4",
    25: "bomb_special_5",
    26: "bomb_special_6",
    30: "rainbow_special",
    90: "obstacle_generic",
    91: "obstacle_ice",
    92: "obstacle_crate",
    93: "obstacle_cloud",
}


def is_obstacle(tile_id: int) -> bool:
    """Return True if ``tile_id`` represents an immovable obstacle."""
    return int(tile_id) >= OBSTACLE_MIN_ID


def is_rainbow(tile_id: int) -> bool:
    """Return True if ``tile_id`` is a rainbow / wildcard special tile."""
    return int(tile_id) == RAINBOW_TILE_ID


def is_line_special(tile_id: int) -> bool:
    return 11 <= int(tile_id) <= 16


def is_bomb_special(tile_id: int) -> bool:
    return 21 <= int(tile_id) <= 26


def is_special(tile_id: int) -> bool:
    """Return True if ``tile_id`` is any special tile (line, bomb, or rainbow)."""
    tid = int(tile_id)
    return is_line_special(tid) or is_bomb_special(tid) or is_rainbow(tid)


def tile_color(tile_id: int) -> int:
    """Return base color ID (1..6) for normal/colored special tiles, or 0 otherwise."""
    tid = int(tile_id)
    if 1 <= tid <= 6:
        return tid
    if 11 <= tid <= 16 or 21 <= tid <= 26:
        return tid % 10
    return 0


def tile_label_name(tile_id: int) -> str:
    """Return compact human-readable overlay label for debug rendering."""
    tid = int(tile_id)
    if tid == 0:
        return "0"
    if 1 <= tid <= 6:
        return str(tid)
    if is_line_special(tid):
        return f"L{tid % 10}"
    if is_bomb_special(tid):
        return f"B{tid % 10}"
    if is_rainbow(tid):
        return "W"
    if is_obstacle(tid):
        return "X"
    return str(tid)


def center_crop(image: np.ndarray, ratio: float) -> np.ndarray:
    """Return the central ``ratio`` portion of an image (e.g., 0.6 = 60%)."""
    if image.ndim < 2:
        raise ValueError(f"Expected an image, got shape {image.shape}")
    h, w = image.shape[:2]
    if ratio <= 0 or ratio > 1:
        raise ValueError("center_crop_ratio must be in (0, 1]")
    ch = max(1, int(h * ratio))
    cw = max(1, int(w * ratio))
    y1 = (h - ch) // 2
    x1 = (w - cw) // 2
    return image[y1 : y1 + ch, x1 : x1 + cw]


def compute_hsv_hist(image: np.ndarray) -> np.ndarray:
    """Compute a normalized 2D HSV histogram (H x S) for a BGR image."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected BGR image, got shape {image.shape}")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist.flatten()


# ---------------------------------------------------------------------------
# Pluggable classifier protocol & backends
# ---------------------------------------------------------------------------


class TileClassifier(Protocol):
    """Protocol implemented by all VisionEngine tile classifier backends."""

    @property
    def backend_name(self) -> str: ...
    def predict_board(self, tiles: list[list[np.ndarray]]) -> list[list[int]]: ...


class HsvTemplateClassifier:
    """Classic HSV 2D histogram correlation classifier."""

    def __init__(
        self,
        *,
        match_threshold: float = 0.60,
        center_crop_ratio: float = 0.60,
    ) -> None:
        self.match_threshold = float(match_threshold)
        self.center_crop_ratio = float(center_crop_ratio)
        self.template_histograms: dict[int, list[np.ndarray]] = {}

    @property
    def backend_name(self) -> str:
        return "hsv"

    def load_templates(self, template_dir: str | Path = "templates") -> int:
        """Load template PNGs from numeric subdirectories (1..6, 11..16, 30, 90..)."""
        path = Path(template_dir)
        if not path.is_dir():
            raise FileNotFoundError(f"Template directory not found: {path}")

        self.template_histograms.clear()
        total_loaded = 0

        for class_dir in sorted(
            path.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 9999
        ):
            if not class_dir.is_dir():
                continue
            try:
                class_id = int(class_dir.name)
            except ValueError:
                continue

            histograms: list[np.ndarray] = []
            for img_path in sorted(class_dir.glob("*.png")):
                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                cropped = center_crop(img, self.center_crop_ratio)
                histograms.append(compute_hsv_hist(cropped))

            if histograms:
                self.template_histograms[class_id] = histograms
                total_loaded += len(histograms)
                print(
                    f"[HsvTemplateClassifier] Loaded {len(histograms)} template(s) "
                    f"for class {class_id}"
                )

        if not self.template_histograms:
            print(
                "[HsvTemplateClassifier] WARNING: No templates loaded. "
                "predict_board will return all zeros."
            )
        return total_loaded

    def predict_board(self, tiles: list[list[np.ndarray]]) -> list[list[int]]:
        if not self.template_histograms:
            return [[0 for _ in row] for row in tiles]

        result: list[list[int]] = []
        for row in tiles:
            result_row: list[int] = []
            for tile in row:
                cropped = center_crop(tile, self.center_crop_ratio)
                tile_hist = compute_hsv_hist(cropped)

                best_id = 0
                best_score = -1.0
                for class_id, templates in self.template_histograms.items():
                    for tmpl_hist in templates:
                        score = cv2.compareHist(tile_hist, tmpl_hist, cv2.HISTCMP_CORREL)
                        if score > best_score:
                            best_score = score
                            best_id = class_id

                result_row.append(best_id if best_score >= self.match_threshold else 0)
            result.append(result_row)
        return result


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class OnnxTileClassifier:
    """Batched ONNX tile classifier supporting normal tiles, specials, and obstacles.

    Uses ``onnxruntime`` when available, falling back to ``cv2.dnn.readNetFromONNX``.
    Accepts an injectable ``inference_fn(batch_nchw) -> logits`` for offline tests.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        labels_path: str | Path | None = None,
        class_ids: Sequence[int] | None = None,
        input_size: int = 48,
        center_crop_ratio: float = 0.85,
        confidence_threshold: float = 0.75,
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
        inference_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.confidence_threshold = float(confidence_threshold)
        self.input_size = int(input_size)
        self.center_crop_ratio = float(center_crop_ratio)
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(std, dtype=np.float32).reshape(1, 3, 1, 1)
        self.class_ids: list[int] = list(class_ids) if class_ids is not None else []

        self._ort_session: Any | None = None
        self._ort_input_name: str = ""
        self._cv_net: Any | None = None
        self._inference_fn = inference_fn
        self._runtime_name: str = "injected" if inference_fn is not None else "uninitialized"

        # Load companion metadata JSON if available
        meta_path = self._resolve_meta_path(labels_path)
        if meta_path is not None and meta_path.is_file():
            self._load_metadata(meta_path)

        if self._inference_fn is None:
            if self.model_path is None:
                raise ValueError("OnnxTileClassifier requires model_path or inference_fn")
            self._load_model(self.model_path)

    @property
    def backend_name(self) -> str:
        return "onnx"

    @property
    def runtime_name(self) -> str:
        return self._runtime_name

    def _resolve_meta_path(self, labels_path: str | Path | None) -> Path | None:
        if labels_path:
            return Path(labels_path)
        if self.model_path is not None:
            return self.model_path.with_suffix(".meta.json")
        return None

    def _load_metadata(self, meta_path: Path) -> None:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if "class_ids" in meta and not self.class_ids:
            self.class_ids = [int(x) for x in meta["class_ids"]]
        if "input_size" in meta:
            input_size = int(meta["input_size"])
            if input_size <= 0:
                raise ValueError(f"input_size must be > 0, got {input_size}")
            self.input_size = input_size
        if "center_crop_ratio" in meta:
            ratio = float(meta["center_crop_ratio"])
            if not (0.0 < ratio <= 1.0):
                raise ValueError(f"center_crop_ratio must be in (0, 1], got {ratio}")
            self.center_crop_ratio = ratio
        if "mean" in meta:
            if len(meta["mean"]) != 3:
                raise ValueError(f"mean must have length 3, got {len(meta['mean'])}")
            mean_arr = np.array(meta["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
            if not np.all(np.isfinite(mean_arr)):
                raise ValueError("mean must contain only finite values")
            self.mean = mean_arr
        if "std" in meta:
            if len(meta["std"]) != 3:
                raise ValueError(f"std must have length 3, got {len(meta['std'])}")
            std_arr = np.array(meta["std"], dtype=np.float32).reshape(1, 3, 1, 1)
            if not np.all(np.isfinite(std_arr)) or np.any(std_arr == 0.0):
                raise ValueError("std must contain only finite non-zero values")
            self.std = std_arr

    def _load_model(self, model_path: Path) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {model_path}")

        try:
            import onnxruntime as ort

            self._ort_session = ort.InferenceSession(
                str(model_path),
                providers=["CPUExecutionProvider"],
            )
            self._ort_input_name = self._ort_session.get_inputs()[0].name
            self._runtime_name = "onnxruntime"
            print(f"[OnnxTileClassifier] Loaded {model_path} via onnxruntime")
            return
        except ImportError:
            pass

        self._cv_net = cv2.dnn.readNetFromONNX(str(model_path))
        self._runtime_name = "opencv_dnn"
        print(f"[OnnxTileClassifier] Loaded {model_path} via cv2.dnn")

    def preprocess_batch(self, tiles: Sequence[np.ndarray]) -> np.ndarray:
        """Convert BGR tile crops into normalized NCHW float32 tensor."""
        batch = np.empty((len(tiles), 3, self.input_size, self.input_size), dtype=np.float32)
        for idx, tile in enumerate(tiles):
            if tile.ndim != 3 or tile.shape[2] != 3:
                raise ValueError(
                    f"Expected 3-channel BGR tile image, got shape {tile.shape}"
                )
            cropped = center_crop(tile, self.center_crop_ratio)
            resized = cv2.resize(
                cropped,
                (self.input_size, self.input_size),
                interpolation=cv2.INTER_AREA,
            )
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            batch[idx] = np.transpose(rgb, (2, 0, 1))
        return (batch - self.mean) / self.std

    def _run_logits(self, batch: np.ndarray) -> np.ndarray:
        if self._inference_fn is not None:
            return np.asarray(self._inference_fn(batch), dtype=np.float32)
        if self._ort_session is not None:
            outputs = self._ort_session.run(None, {self._ort_input_name: batch})
            return np.asarray(outputs[0], dtype=np.float32)
        if self._cv_net is not None:
            self._cv_net.setInput(batch)
            return np.asarray(self._cv_net.forward(), dtype=np.float32)
        raise RuntimeError("ONNX classifier runtime is not initialized")

    def predict_batch(self, tiles: Sequence[np.ndarray]) -> list[tuple[int, float]]:
        """Predict ``(class_id, confidence)`` for a flat batch of BGR tiles."""
        if not tiles:
            return []
        batch = self.preprocess_batch(tiles)
        logits = self._run_logits(batch)
        if logits.ndim != 2 or logits.shape[0] != len(tiles):
            raise RuntimeError(
                f"Unexpected ONNX output shape {logits.shape} for batch size {len(tiles)}"
            )

        is_probs = (
            np.all(logits >= 0.0)
            and np.all(logits <= 1.0)
            and np.allclose(np.sum(logits, axis=1), 1.0, atol=1e-3)
        )
        probs = logits if is_probs else _softmax(logits)
        indices = np.argmax(probs, axis=1)
        confs = probs[np.arange(len(tiles)), indices]

        num_classes = logits.shape[1]
        if self.class_ids:
            if len(self.class_ids) != num_classes:
                raise ValueError(
                    f"class_ids length ({len(self.class_ids)}) does not match "
                    f"model output classes ({num_classes})"
                )
            class_map = self.class_ids
        else:
            class_map = list(range(num_classes))

        results: list[tuple[int, float]] = []
        for cls_idx, conf in zip(indices, confs):
            conf_f = float(conf)
            if conf_f >= self.confidence_threshold:
                results.append((int(class_map[int(cls_idx)]), conf_f))
            else:
                results.append((0, conf_f))
        return results

    def predict_board(self, tiles: list[list[np.ndarray]]) -> list[list[int]]:
        """Run a single batched forward pass for the entire 2D board grid."""
        if not tiles or not tiles[0]:
            return []
        rows = len(tiles)
        cols = len(tiles[0])
        flat_tiles = [tile for row in tiles for tile in row]
        preds = self.predict_batch(flat_tiles)

        matrix: list[list[int]] = []
        cursor = 0
        for _ in range(rows):
            matrix.append([preds[cursor + c][0] for c in range(cols)])
            cursor += cols
        return matrix
