"""Safety guardrails for automated UI interaction (purchase/payment protection)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

DEFAULT_BLOCKED_KEYWORDS: tuple[str, ...] = (
    "支付",
    "购买",
    "充值",
    "元",
    "￥",
    "¥",
    "开通",
    "续费",
    "钻石",
    "微信支付",
    "支付宝",
    "立即付款",
    "确认支付",
    "月卡",
    "首充",
)

DEFAULT_SAFE_DISMISS_KEYWORDS: tuple[str, ...] = (
    "关闭",
    "取消",
    "跳过",
    "暂不",
    "返回",
    "close",
    "cancel",
    "skip",
)

DEFAULT_BLOCKED_SCREEN_TYPES: frozenset[str] = frozenset(
    {"purchase_prompt", "payment", "store_checkout"}
)


@dataclass(frozen=True)
class UiAction:
    """Structured UI action returned by L1 template, L2 OCR, or L3 VLM."""

    action: str  # "tap" | "back" | "wait" | "pause"
    point: tuple[int, int] | None = None
    source: str = ""  # "template" | "ocr" | "vlm" | "recovery"
    label: str = ""
    confidence: float = 1.0
    reason: str = ""
    screen_type: str = "unknown"


class SafetyGuard:
    """Validate UI actions before execution to prevent accidental purchases or invalid taps."""

    def __init__(
        self,
        *,
        blocked_keywords: Iterable[str] = DEFAULT_BLOCKED_KEYWORDS,
        safe_dismiss_keywords: Iterable[str] = DEFAULT_SAFE_DISMISS_KEYWORDS,
        blocked_screen_types: Iterable[str] = DEFAULT_BLOCKED_SCREEN_TYPES,
        min_vlm_confidence: float = 0.70,
    ) -> None:
        self.blocked_keywords = tuple(k.strip() for k in blocked_keywords if str(k).strip())
        self.safe_dismiss_keywords = tuple(
            k.strip().lower() for k in safe_dismiss_keywords if str(k).strip()
        )
        self.blocked_screen_types = frozenset(
            s.strip().lower() for s in blocked_screen_types if str(s).strip()
        )
        self.min_vlm_confidence = float(min_vlm_confidence)

    def contains_blocked_text(self, text: str) -> str | None:
        """Return the first blocked keyword found in ``text``, or None."""
        if not text:
            return None
        lowered = text.lower()
        for kw in self.blocked_keywords:
            if kw.lower() in lowered:
                return kw
        return None

    def is_safe_dismiss_label(self, label: str) -> bool:
        lowered = (label or "").strip().lower()
        if not lowered:
            return False
        return any(kw in lowered for kw in self.safe_dismiss_keywords)

    def validate_action(
        self,
        action: UiAction,
        frame_shape: tuple[int, ...],
    ) -> tuple[bool, str]:
        """Validate a UI action before sending input to the device."""
        if action.action in {"wait", "back", "pause"}:
            return True, "ok"

        if action.action != "tap":
            return False, f"unsupported action type: {action.action!r}"

        if action.point is None or len(action.point) != 2:
            return False, "tap action missing coordinates"

        height, width = int(frame_shape[0]), int(frame_shape[1])
        x, y = int(action.point[0]), int(action.point[1])
        if not (0 <= x < width and 0 <= y < height):
            return False, f"tap point {(x, y)} out of frame bounds {width}x{height}"

        if action.source == "vlm" and action.confidence < self.min_vlm_confidence:
            return (
                False,
                f"VLM confidence {action.confidence:.2f} below threshold {self.min_vlm_confidence:.2f}",
            )

        screen_type = (action.screen_type or "").strip().lower()
        if screen_type in self.blocked_screen_types and not self.is_safe_dismiss_label(action.label):
            return False, f"blocked purchase/payment screen_type={screen_type!r}"

        # Check label directly for payment/purchase terms
        blocked_in_label = self.contains_blocked_text(action.label)
        if blocked_in_label is not None:
            return False, f"blocked keyword {blocked_in_label!r} in label {action.label!r}"

        # Check reason unless it is explicitly a safe dismiss action
        if not self.is_safe_dismiss_label(action.label):
            blocked_in_reason = self.contains_blocked_text(action.reason)
            if blocked_in_reason is not None:
                return False, f"blocked keyword {blocked_in_reason!r} in reason"

        return True, "ok"
