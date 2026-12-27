"""Offline unit tests for Phase 5: FrameStabilizer, SafetyGuard, UiDetector, VLM, and FSM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import pytest

from config_loader import normalize_config
from frame_stabilizer import FrameStabilizer
from logic_solver import LogicSolver
from main_bot import BotLoop
from safety_guard import SafetyGuard, UiAction
from state_machine import BotState, GameStateMachine
from ui_detector import UiDetector
from vlm_fallback import VlmFallbackClient


# ---------------------------------------------------------------------------
# 1. FrameStabilizer
# ---------------------------------------------------------------------------


def test_frame_stabilizer_waits_for_consecutive_stable_frames() -> None:
    stab = FrameStabilizer(enabled=True, mad_threshold=2.0, required_stable_frames=2, max_settle_sec=5.0)
    f_a = np.full((20, 20, 3), 10, dtype=np.uint8)
    f_b = np.full((20, 20, 3), 90, dtype=np.uint8)

    stab.arm(now=0.0)
    assert stab.update(f_a, now=0.1)[0] is False  # baseline frame
    assert stab.update(f_b, now=0.2)[0] is False  # big change (MAD=80)
    assert stab.update(f_b, now=0.3)[0] is False  # 1st stable frame
    settled, mad = stab.update(f_b, now=0.4)      # 2nd stable frame -> settled!
    assert settled is True
    assert mad == pytest.approx(0.0)


def test_frame_stabilizer_timeout_failsafe() -> None:
    stab = FrameStabilizer(enabled=True, mad_threshold=1.0, required_stable_frames=3, max_settle_sec=1.0)
    stab.arm(now=10.0)
    f1 = np.full((10, 10, 3), 0, dtype=np.uint8)
    f2 = np.full((10, 10, 3), 200, dtype=np.uint8)
    assert stab.update(f1, now=10.2)[0] is False
    assert stab.update(f2, now=10.5)[0] is False
    # Timeout reached at 11.1s -> force settle
    assert stab.update(f1, now=11.1)[0] is True


# ---------------------------------------------------------------------------
# 2. SafetyGuard
# ---------------------------------------------------------------------------


def test_safety_guard_blocks_purchase_keywords_and_screen_types() -> None:
    guard = SafetyGuard(min_vlm_confidence=0.75)

    # Normal tap passes
    ok, _ = guard.validate_action(
        UiAction(action="tap", point=(100, 200), source="vlm", label="下一关", confidence=0.90, screen_type="level_win"),
        (1600, 720, 3),
    )
    assert ok is True

    # Blocked purchase label
    ok, reason = guard.validate_action(
        UiAction(action="tap", point=(100, 200), source="ocr", label="立即购买6元礼包", confidence=0.99),
        (1600, 720, 3),
    )
    assert ok is False
    assert "blocked keyword" in reason

    # Blocked purchase_prompt screen unless safe dismiss
    ok, _ = guard.validate_action(
        UiAction(action="tap", point=(100, 200), source="vlm", label="confirm", confidence=0.95, screen_type="purchase_prompt"),
        (1600, 720, 3),
    )
    assert ok is False

    # Safe dismiss 'close' on purchase_prompt is allowed
    ok, _ = guard.validate_action(
        UiAction(action="tap", point=(650, 120), source="vlm", label="close", confidence=0.95, screen_type="purchase_prompt"),
        (1600, 720, 3),
    )
    assert ok is True

    # Low VLM confidence blocked
    ok, _ = guard.validate_action(
        UiAction(action="tap", point=(100, 200), source="vlm", label="next", confidence=0.50),
        (1600, 720, 3),
    )
    assert ok is False

    # Out-of-bounds tap blocked
    ok, _ = guard.validate_action(
        UiAction(action="tap", point=(999, 200), source="template", label="close", confidence=0.95),
        (1600, 720, 3),
    )
    assert ok is False


# ---------------------------------------------------------------------------
# 3. UiDetector (L1 template + L2 OCR)
# ---------------------------------------------------------------------------


def test_ui_detector_l1_multiscale_template_match(tmp_path: Path) -> None:
    # Create a distinctive textured button template (30x50)
    rng = np.random.default_rng(42)
    btn = rng.integers(30, 240, size=(30, 50, 3), dtype=np.uint8)
    ui_dir = tmp_path / "ui" / "close"
    ui_dir.mkdir(parents=True)
    cv2.imwrite(str(ui_dir / "x.png"), btn)

    # Embed a 1.1x scaled copy of the button at (120, 80) in a 300x300 frame
    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    scaled_btn = cv2.resize(btn, (55, 33), interpolation=cv2.INTER_AREA)
    frame[80 : 80 + 33, 120 : 120 + 55] = scaled_btn

    detector = UiDetector(
        ui_template_dir=tmp_path / "ui",
        template_threshold=0.80,
        template_scales=(0.9, 1.0, 1.1),
        ocr_enabled=False,
    )
    action = detector.detect(frame)
    assert action is not None
    assert action.source == "template"
    assert action.label == "close"
    assert action.point is not None
    assert abs(action.point[0] - (120 + 27)) <= 3
    assert abs(action.point[1] - (80 + 16)) <= 3


def test_ui_detector_l2_ocr_matches_action_and_guards_purchase() -> None:
    frame = np.zeros((400, 300, 3), dtype=np.uint8)

    # Case A: Normal level win screen
    def fake_ocr_win(_img: np.ndarray) -> tuple[list[Any], float]:
        return (
            [
                [[[100, 300], [200, 300], [200, 340], [100, 340]], "下一关", 0.95],
            ],
            0.05,
        )

    det_win = UiDetector(ocr_enabled=True, ocr_engine=fake_ocr_win)
    act = det_win.detect(frame)
    assert act is not None
    assert act.source == "ocr"
    assert act.action == "tap"
    assert act.point == (150, 320)

    # Case B: Purchase prompt with "立即购买 6元" + "确定" -> must NOT tap "确定", must back out!
    def fake_ocr_pay(_img: np.ndarray) -> tuple[list[Any], float]:
        return (
            [
                [[[50, 100], [250, 100], [250, 140], [50, 140]], "首充6元礼包", 0.96],
                [[[100, 300], [200, 300], [200, 340], [100, 340]], "确定", 0.94],
            ],
            0.05,
        )

    det_pay = UiDetector(ocr_enabled=True, ocr_engine=fake_ocr_pay)
    act_pay = det_pay.detect(frame)
    assert act_pay is not None
    assert act_pay.action == "back"
    assert act_pay.screen_type == "purchase_prompt"


# ---------------------------------------------------------------------------
# 4. VlmFallbackClient
# ---------------------------------------------------------------------------


def test_vlm_fallback_parses_json_and_enforces_cooldown_and_budget() -> None:
    calls = 0

    def fake_transport(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        assert payload["messages"][1]["content"][1]["image_url"]["url"].startswith(
            "data:image/jpeg;base64,"
        )
        return {
            "choices": [
                {
                    "message": {
                        "content": '```json\n{"screen_type":"level_win","action":"tap","point_norm":[500,800],"confidence":0.92,"label":"next","reason":"click next level"}\n```'
                    }
                }
            ]
        }

    client = VlmFallbackClient(
        enabled=True,
        cooldown_sec=5.0,
        max_calls_per_hour=2,
        transport_fn=fake_transport,
    )
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    act1 = client.decide(frame, now=100.0)
    assert act1 is not None
    assert act1.action == "tap"
    assert act1.point == (360, 1280)
    assert act1.confidence == pytest.approx(0.92)

    # Within cooldown -> skipped
    assert client.decide(frame, now=102.0) is None
    assert calls == 1

    # After cooldown -> allowed (2nd call)
    assert client.decide(frame, now=106.0) is not None
    assert calls == 2

    # Hourly budget (2) exhausted -> skipped
    assert client.decide(frame, now=200.0) is None
    assert calls == 2


# ---------------------------------------------------------------------------
# 5. GameStateMachine End-to-End
# ---------------------------------------------------------------------------


class DummyController:
    def __init__(self, frames: list[np.ndarray] | None = None) -> None:
        self._frames = frames or []
        self.swipes: list[tuple[int, int, int, int, int]] = []
        self.taps: list[tuple[int, int]] = []
        self.backs: int = 0
        self.stopped = False

    def iter_video_frames(self, fps: float = 10.0, backend: str | None = None) -> Iterator[np.ndarray]:
        yield from self._frames

    def stop_video_stream(self) -> None:
        self.stopped = True

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int = 120) -> None:
        self.swipes.append((x1, y1, x2, y2, duration))

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))

    def press_back(self) -> None:
        self.backs += 1


class DummyVision:
    def __init__(self, matrices: list[list[list[int]]]) -> None:
        self._matrices = list(matrices)
        self.debug_files: list[Path] = []

    def extract_board(self, frame: np.ndarray) -> np.ndarray:
        return frame

    def split_grid(self, board: np.ndarray) -> list[list[np.ndarray]]:
        return [[board]]

    def predict_board(self, _tiles: list[list[np.ndarray]]) -> list[list[int]]:
        return self._matrices.pop(0) if len(self._matrices) > 1 else self._matrices[0]

    def grid_to_screen(self, row: int, col: int) -> tuple[int, int]:
        return col * 50 + 25, row * 50 + 25

    def save_debug_image(self, _frame: np.ndarray, _matrix: list[list[int]], path: str | Path) -> None:
        self.debug_files.append(Path(path))


def test_fsm_settling_gate_and_vlm_purchase_safety_intercept(tmp_path: Path) -> None:
    valid_board = [
        [1, 1, 2, 1],
        [3, 4, 5, 6],
        [4, 5, 6, 3],
        [5, 6, 3, 4],
    ]
    empty_board = [[0] * 4 for _ in range(4)]

    # VLM tries to tap a purchase prompt -> SafetyGuard MUST block tap and press BACK instead
    def vlm_purchase_transport(_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "screen_type": "purchase_prompt",
                                "action": "tap",
                                "point_norm": [500, 700],
                                "confidence": 0.95,
                                "label": "立即购买",
                                "reason": "buy package",
                            }
                        )
                    }
                }
            ]
        }

    cfg = normalize_config(
        {
            "stabilizer": {"enabled": True, "mad_threshold": 2.0, "required_stable_frames": 1, "max_settle_sec": 5.0},
            "ui": {"ocr_enabled": False},
            "fsm": {"vlm_trigger_invalid_frames": 2, "max_ui_retries": 3, "pause_on_escalation": True},
            "timing": {
                "coordinate_jitter_px": 0,
                "post_swipe_wait_sec": [0.0, 0.0],
                "dead_board_wait_sec": 0.0,
                "invalid_board_wait_sec": 0.0,
            },
            "debug": {"enabled": True, "save_dir": str(tmp_path / "dbg")},
        }
    )

    ctrl = DummyController()
    vision = DummyVision([valid_board, empty_board, empty_board])
    vlm = VlmFallbackClient(enabled=True, cooldown_sec=0.0, transport_fn=vlm_purchase_transport)

    fsm = GameStateMachine(
        config=cfg,
        controller=ctrl,
        vision=vision,
        solver=LogicSolver(),
        ui_detector=UiDetector(ocr_enabled=False),
        vlm_client=vlm,
    )

    f1 = np.full((200, 200, 3), 20, dtype=np.uint8)
    f_anim = np.full((200, 200, 3), 180, dtype=np.uint8)
    f_popup = np.full((200, 200, 3), 50, dtype=np.uint8)

    # Frame 1: valid board -> swipe executed & stabilizer armed
    assert fsm.step(f1, now=1.0) == BotState.EXECUTE_SWIPE
    assert len(ctrl.swipes) == 1

    # Frame 2 & 3: animation still changing -> WAIT_SETTLE
    assert fsm.step(f_anim, now=1.1) == BotState.WAIT_SETTLE
    assert fsm.step(f_popup, now=1.2) == BotState.WAIT_SETTLE

    # Frame 4: f_popup repeated -> settled! Reads empty_board (invalid_streak=1, below VLM trigger 2)
    assert fsm.step(f_popup, now=1.3) == BotState.UI_DISPATCH
    assert fsm.stats["vlm_calls"] == 0

    # Frame 5: still empty_board (invalid_streak=2) -> triggers VLM -> SafetyGuard blocks tap & presses BACK
    assert fsm.step(f_popup, now=1.4) == BotState.UI_DISPATCH
    assert fsm.stats["vlm_calls"] == 1
    assert fsm.stats["safety_blocks"] == 1
    assert ctrl.taps == []
    assert ctrl.backs == 1


def test_bot_loop_stops_cleanly_on_fsm_pause_escalation(tmp_path: Path) -> None:
    empty_board = [[0] * 4 for _ in range(4)]

    # Always return a safe tap so retry count hits max_ui_retries=2 and escalates to PAUSED
    def fake_ocr_stuck(_img: np.ndarray) -> tuple[list[Any], float]:
        return ([[[[10, 10], [50, 10], [50, 50], [10, 50]], "继续", 0.95]], 0.01)

    frames = [np.zeros((200, 200, 3), dtype=np.uint8) for _ in range(10)]
    ctrl = DummyController(frames)
    vision = DummyVision([empty_board])

    bot = BotLoop(
        config={
            "stabilizer": {"enabled": False},
            "fsm": {"max_ui_retries": 2, "pause_on_escalation": True},
            "timing": {
                "coordinate_jitter_px": 0,
                "post_swipe_wait_sec": [0.0, 0.0],
                "invalid_board_wait_sec": 0.0,
            },
            "debug": {"enabled": True, "save_dir": str(tmp_path / "dbg")},
        },
        controller=ctrl,
        vision=vision,  # type: ignore[arg-type]
        solver=LogicSolver(),
        ui_detector=UiDetector(ocr_enabled=True, ocr_engine=fake_ocr_stuck),
        load_templates=False,
    )

    bot.run(fps=10.0)
    assert bot.state == BotState.PAUSED
    assert bot.stats["total_frames"] == 3  # stopped early instead of consuming all 10 frames
    assert vision.debug_files == [tmp_path / "dbg" / "stuck_ui_escalation.png"]
