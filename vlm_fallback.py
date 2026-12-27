"""Phase 5 System-2 VLM fallback client for unseen popups and recovery.

Uses Python's standard library (urllib + json + base64) to call any
OpenAI-compatible Vision Chat Completions endpoint (Gemini OpenAI compat,
Qwen-VL, Doubao/Volcengine, OpenRouter, or local UI-TARS / vLLM).
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.request
from collections import deque
from typing import Any, Callable

import cv2
import numpy as np

from safety_guard import UiAction

SYSTEM_PROMPT = (
    "You are a UI navigation assistant for an Android Match-3 game (Tiantian Aixiaochu). "
    "Analyze the screenshot and return STRICT JSON only with keys: "
    '{"screen_type": "popup_ad|level_win|level_fail|lobby|purchase_prompt|loading|unknown", '
    '"action": "tap|back|wait|pause", '
    '"point_norm": [x_0_to_1000, y_0_to_1000] or null, '
    '"confidence": 0.0_to_1.0, '
    '"label": "short button label", '
    '"reason": "short explanation"}. '
    "SAFETY RULE: NEVER tap any payment, purchase, recharge, subscription, or real-money button. "
    "If a purchase/payment dialog is shown, either tap its close/cancel 'X' button (with label='close') "
    "or return action='back' with screen_type='purchase_prompt'."
)


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from raw model text or fenced markdown."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("VLM response JSON must be an object")
    return data


class VlmFallbackClient:
    """Rate-limited System-2 VLM client with strict JSON action parsing."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        base_url: str = "",
        model: str = "",
        api_key: str = "",
        api_key_env: str = "ALPHATILE_VLM_API_KEY",
        timeout_sec: float = 15.0,
        cooldown_sec: float = 5.0,
        max_calls_per_hour: int = 60,
        max_image_side: int = 720,
        jpeg_quality: int = 75,
        transport_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.base_url = base_url.strip().rstrip("/")
        self.model = model.strip()
        self._explicit_api_key = api_key.strip()
        self.api_key_env = api_key_env.strip()
        self.timeout_sec = float(timeout_sec)
        self.cooldown_sec = float(cooldown_sec)
        self.max_calls_per_hour = int(max_calls_per_hour)
        self.max_image_side = int(max_image_side)
        self.jpeg_quality = int(jpeg_quality)
        self._transport_fn = transport_fn

        self._last_call_at: float | None = None
        self._call_timestamps: deque[float] = deque()

    @property
    def api_key(self) -> str:
        if self._explicit_api_key:
            return self._explicit_api_key
        return os.environ.get(self.api_key_env, "").strip()

    def can_call(self, now: float | None = None) -> tuple[bool, str]:
        if not self.enabled:
            return False, "vlm disabled"
        if self._transport_fn is None and (not self.base_url or not self.model):
            return False, "vlm base_url/model not configured"

        current = time.monotonic() if now is None else float(now)
        if self._last_call_at is not None and (current - self._last_call_at) < self.cooldown_sec:
            return False, "cooldown active"

        cutoff = current - 3600.0
        while self._call_timestamps and self._call_timestamps[0] < cutoff:
            self._call_timestamps.popleft()
        if len(self._call_timestamps) >= self.max_calls_per_hour:
            return False, "hourly call budget reached"

        return True, "ok"

    def encode_frame_jpeg_b64(self, frame: np.ndarray) -> str:
        """Resize frame to ``max_image_side`` and encode as base64 JPEG."""
        h, w = frame.shape[:2]
        longest = max(h, w)
        if longest > self.max_image_side > 0:
            scale = self.max_image_side / float(longest)
            resized = cv2.resize(
                frame,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = frame
        ok, encoded = cv2.imencode(
            ".jpg",
            resized,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            raise RuntimeError("Failed to encode frame as JPEG for VLM")
        return base64.b64encode(encoded.tobytes()).decode("ascii")

    def _default_transport(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def decide(
        self,
        frame: np.ndarray,
        *,
        context_note: str = "",
        recent_actions: list[str] | None = None,
        now: float | None = None,
    ) -> UiAction | None:
        """Query the VLM for a structured UI action, respecting cooldown and budget."""
        current = time.monotonic() if now is None else float(now)
        allowed, _reason = self.can_call(now=current)
        if not allowed:
            return None

        img_b64 = self.encode_frame_jpeg_b64(frame)
        user_text = (
            f"Context: {context_note or 'Board invalid or stuck.'}\n"
            f"Recent actions: {recent_actions or []}\n"
            "Return strict JSON with the single best safe action."
        )
        payload = {
            "model": self.model or "vlm",
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                        },
                    ],
                },
            ],
        }

        self._last_call_at = current
        self._call_timestamps.append(current)

        transport = self._transport_fn or self._default_transport
        response = transport(payload)

        content = (
            response.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        if not isinstance(content, str) or not content.strip():
            return None

        parsed = _extract_json_object(content)
        action_name = str(parsed.get("action", "wait")).strip().lower()
        screen_type = str(parsed.get("screen_type", "unknown")).strip().lower()
        label = str(parsed.get("label", "")).strip()
        reason = str(parsed.get("reason", "")).strip()
        confidence = float(parsed.get("confidence", 0.0))

        point: tuple[int, int] | None = None
        point_norm = parsed.get("point_norm")
        if action_name == "tap" and isinstance(point_norm, (list, tuple)) and len(point_norm) == 2:
            h, w = frame.shape[:2]
            nx = max(0.0, min(1000.0, float(point_norm[0])))
            ny = max(0.0, min(1000.0, float(point_norm[1])))
            px = min(w - 1, max(0, int(round(nx / 1000.0 * w))))
            py = min(h - 1, max(0, int(round(ny / 1000.0 * h))))
            point = (px, py)

        return UiAction(
            action=action_name,
            point=point,
            source="vlm",
            label=label,
            confidence=confidence,
            reason=reason,
            screen_type=screen_type,
        )
