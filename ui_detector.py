"""Phase 5 UI detector: L1 multi-scale template matching + L2 optional RapidOCR."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from safety_guard import SafetyGuard, UiAction

DEFAULT_BUTTON_PRIORITY: tuple[str, ...] = (
    "close",
    "skip",
    "continue",
    "next_level",
    "start",
    "restart",
    "claim",
    "ok",
)

DEFAULT_OCR_KEYWORDS: tuple[str, ...] = (
    "跳过",
    "关闭",
    "继续",
    "下一关",
    "开始游戏",
    "再来一局",
    "重新开始",
    "领取",
    "确定",
)


class UiDetector:
    """Detect non-board UI buttons using fast L1 templates and L2 local OCR."""

    def __init__(
        self,
        *,
        button_templates: dict[str, str | Path] | None = None,
        ui_template_dir: str | Path | None = None,
        template_threshold: float = 0.80,
        template_scales: Sequence[float] = (0.9, 1.0, 1.1),
        button_priority: Sequence[str] = DEFAULT_BUTTON_PRIORITY,
        ocr_enabled: bool = True,
        ocr_keywords: Sequence[str] = DEFAULT_OCR_KEYWORDS,
        ocr_min_score: float = 0.60,
        ocr_engine: Callable[[np.ndarray], Any] | None = None,
        safety_guard: SafetyGuard | None = None,
    ) -> None:
        self.template_threshold = float(template_threshold)
        self.template_scales = tuple(float(s) for s in template_scales if float(s) > 0)
        self.button_priority = tuple(button_priority)
        self.ocr_enabled = bool(ocr_enabled)
        self.ocr_keywords = tuple(ocr_keywords)
        self.ocr_min_score = float(ocr_min_score)
        self.safety_guard = safety_guard if safety_guard is not None else SafetyGuard()

        self._ocr_engine = ocr_engine
        self._ocr_init_attempted = ocr_engine is not None
        self._button_images: dict[str, list[np.ndarray]] = {}

        if button_templates:
            self.load_button_templates(button_templates)
        if ui_template_dir is not None:
            self.load_ui_template_dir(ui_template_dir)

    def load_button_templates(self, mapping: dict[str, str | Path]) -> int:
        """Load individual button template files mapped by label."""
        loaded = 0
        for label, raw_path in mapping.items():
            path = Path(raw_path)
            if not path.is_file():
                continue
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            self._button_images.setdefault(label, []).append(img)
            loaded += 1
        return loaded

    def load_ui_template_dir(self, ui_dir: str | Path) -> int:
        """Load button templates organized under ``ui_dir/<label>/*.png``."""
        root = Path(ui_dir)
        if not root.is_dir():
            return 0
        loaded = 0
        for label_dir in sorted(root.iterdir()):
            if not label_dir.is_dir():
                continue
            for img_path in sorted(label_dir.glob("*.png")):
                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                self._button_images.setdefault(label_dir.name, []).append(img)
                loaded += 1
        return loaded

    def _ordered_labels(self) -> list[str]:
        priority_index = {name: i for i, name in enumerate(self.button_priority)}
        return sorted(
            self._button_images.keys(),
            key=lambda name: (priority_index.get(name, len(priority_index)), name),
        )

    def detect_template(self, frame: np.ndarray) -> UiAction | None:
        """L1: Multi-scale normalized cross-correlation template match."""
        if not self._button_images or frame.ndim != 3:
            return None

        fh, fw = frame.shape[:2]
        for label in self._ordered_labels():
            best_score = -1.0
            best_center: tuple[int, int] | None = None

            for tmpl in self._button_images[label]:
                th, tw = tmpl.shape[:2]
                for scale in self.template_scales:
                    sw = max(4, int(round(tw * scale)))
                    sh = max(4, int(round(th * scale)))
                    if sw > fw or sh > fh:
                        continue
                    resized = (
                        tmpl
                        if (sw == tw and sh == th)
                        else cv2.resize(tmpl, (sw, sh), interpolation=cv2.INTER_AREA)
                    )
                    res = cv2.matchTemplate(frame, resized, cv2.TM_CCOEFF_NORMED)
                    _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(res)
                    if max_val > best_score:
                        best_score = float(max_val)
                        best_center = (max_loc[0] + sw // 2, max_loc[1] + sh // 2)

            if best_center is not None and best_score >= self.template_threshold:
                return UiAction(
                    action="tap",
                    point=best_center,
                    source="template",
                    label=label,
                    confidence=best_score,
                    reason=f"L1 template matched '{label}' ({best_score:.2f})",
                )
        return None

    def _get_ocr_engine(self) -> Callable[[np.ndarray], Any] | None:
        if not self.ocr_enabled:
            return None
        if self._ocr_engine is not None:
            return self._ocr_engine
        if self._ocr_init_attempted:
            return None
        self._ocr_init_attempted = True
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr_engine = RapidOCR()
        except ImportError:
            print(
                "[UiDetector] rapidocr-onnxruntime not installed; skipping L2 OCR detection."
            )
            self._ocr_engine = None
        return self._ocr_engine

    @staticmethod
    def _parse_ocr_results(raw: Any) -> list[tuple[tuple[int, int], str, float]]:
        """Normalize RapidOCR output into [(center_xy, text, score), ...]."""
        if raw is None:
            return []
        entries = raw[0] if isinstance(raw, tuple) else raw
        if not entries:
            return []

        parsed: list[tuple[tuple[int, int], str, float]] = []
        for item in entries:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            box, text, score = item[0], str(item[1]).strip(), float(item[2])
            if not text or not box:
                continue
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            cx = int(round(sum(xs) / len(xs)))
            cy = int(round(sum(ys) / len(ys)))
            parsed.append(((cx, cy), text, score))
        return parsed

    def detect_ocr(self, frame: np.ndarray) -> UiAction | None:
        """L2: Match priority UI action keywords via local RapidOCR."""
        engine = self._get_ocr_engine()
        if engine is None:
            return None

        raw = engine(frame)
        items = self._parse_ocr_results(raw)
        if not items:
            return None

        # Detect whether this screen looks like a payment/purchase prompt
        purchase_hit = next(
            (
                hit
                for _pt, text, score in items
                if score >= self.ocr_min_score
                and (hit := self.safety_guard.contains_blocked_text(text)) is not None
            ),
            None,
        )

        for keyword in self.ocr_keywords:
            if purchase_hit is not None and not self.safety_guard.is_safe_dismiss_label(keyword):
                continue
            for center, text, score in items:
                if score < self.ocr_min_score:
                    continue
                if self.safety_guard.contains_blocked_text(text) is not None:
                    continue
                if keyword in text:
                    return UiAction(
                        action="tap",
                        point=center,
                        source="ocr",
                        label=keyword,
                        confidence=score,
                        reason=f"L2 OCR matched '{text}' for keyword '{keyword}' ({score:.2f})",
                        screen_type="purchase_prompt" if purchase_hit else "popup",
                    )

        if purchase_hit is not None:
            return UiAction(
                action="back",
                point=None,
                source="ocr",
                label="back",
                confidence=1.0,
                reason=f"L2 OCR detected purchase keyword '{purchase_hit}'; backing out safely",
                screen_type="purchase_prompt",
            )
        return None

    def detect(self, frame: np.ndarray) -> UiAction | None:
        """Run L1 template match first, then L2 OCR fallback."""
        action = self.detect_template(frame)
        if action is not None:
            return action
        return self.detect_ocr(frame)
