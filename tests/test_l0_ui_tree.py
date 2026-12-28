"""Offline unit tests for L0 /ui_tree fast-path in SafetyGuard and GameStateMachine."""

from __future__ import annotations

from typing import Any

import numpy as np

from config_loader import normalize_config
from frame_stabilizer import FrameStabilizer
from logic_solver import LogicSolver
from safety_guard import SafetyGuard, UiAction
from state_machine import BotState, GameStateMachine


class _StubVision:
    def extract_board(self, frame: np.ndarray) -> np.ndarray:
        return frame

    def split_grid(self, board: np.ndarray) -> list[list[np.ndarray]]:
        return [[board]]

    def predict_board(self, _tiles: Any) -> list[list[int]]:
        # Always invalid board (0% valid) to trigger UI_DISPATCH
        return [[0, 0, 0], [0, 0, 0], [0, 0, 0]]

    def save_debug_image(self, *_args: Any, **_kwargs: Any) -> None:
        return


class _SpyUiDetector:
    def __init__(self, fallback_action: UiAction | None = None) -> None:
        self.calls = 0
        self.fallback_action = fallback_action

    def detect(self, _frame: np.ndarray) -> UiAction | None:
        self.calls += 1
        return self.fallback_action


class _SpyVlmClient:
    enabled = True

    def __init__(self) -> None:
        self.calls = 0

    def decide(self, *_args: Any, **_kwargs: Any) -> UiAction | None:
        self.calls += 1
        return None


class _FakeHttpController:
    def __init__(self, ui_nodes: list[dict[str, Any]]) -> None:
        self.ui_nodes = ui_nodes
        self.taps: list[tuple[int, int]] = []
        self.backs: int = 0
        self.ui_tree_calls: int = 0

    def get_ui_tree(self) -> list[dict[str, Any]]:
        self.ui_tree_calls += 1
        return list(self.ui_nodes)

    def tap(self, x: int, y: int) -> None:
        self.taps.append((int(x), int(y)))

    def press_back(self) -> None:
        self.backs += 1

    def swipe(self, *_args: Any, **_kwargs: Any) -> None:
        return


def _make_fsm(
    controller: _FakeHttpController,
    ui_detector: _SpyUiDetector,
    vlm_client: _SpyVlmClient,
) -> GameStateMachine:
    cfg = normalize_config(
        {
            "timing": {
                "coordinate_jitter_px": 0,
                "invalid_board_wait_sec": 0.0,
                "min_valid_tile_ratio": 0.15,
            },
            "debug": {"enabled": False},
        }
    )
    return GameStateMachine(
        config=cfg,
        controller=controller,
        vision=_StubVision(),
        solver=LogicSolver(),
        stabilizer=FrameStabilizer(enabled=False),
        ui_detector=ui_detector,  # type: ignore[arg-type]
        vlm_client=vlm_client,  # type: ignore[arg-type]
    )


def test_safety_guard_inspect_ui_tree_prioritizes_payment_block_over_close() -> None:
    guard = SafetyGuard()
    nodes = [
        {"text": "关闭", "contentDescription": "", "x": 650, "y": 100, "left": 620, "top": 70, "right": 680, "bottom": 130},
        {"text": "微信支付 6元", "contentDescription": "", "x": 360, "y": 900, "left": 100, "top": 860, "right": 620, "bottom": 940},
    ]
    action = guard.inspect_ui_tree(nodes, frame_shape=(1600, 720, 3))
    assert action is not None
    assert action.action == "back"
    assert action.source == "ui_tree"
    assert action.screen_type == "purchase_prompt"


def test_safety_guard_inspect_ui_tree_matches_content_description_and_skips_invalid_bounds() -> None:
    guard = SafetyGuard()
    nodes = [
        # Zero-area hidden close button should be skipped
        {"text": "关闭", "contentDescription": "", "x": 0, "y": 0, "left": 0, "top": 0, "right": 0, "bottom": 0},
        # Visible ad close icon with text="" and contentDescription="关闭广告"
        {"text": "", "contentDescription": "关闭广告", "x": 680, "y": 90, "left": 650, "top": 60, "right": 710, "bottom": 120},
    ]
    action = guard.inspect_ui_tree(nodes, frame_shape=(1600, 720, 3))
    assert action is not None
    assert action.action == "tap"
    assert action.point == (680, 90)
    assert action.source == "ui_tree"
    assert action.label == "关闭广告"


def test_fsm_l0_ui_tree_blocks_purchase_with_back_and_skips_ocr_vlm() -> None:
    ctrl = _FakeHttpController(
        ui_nodes=[
            {"text": "立即付款", "contentDescription": "", "x": 360, "y": 1200, "left": 200, "top": 1150, "right": 520, "bottom": 1250}
        ]
    )
    detector = _SpyUiDetector()
    vlm = _SpyVlmClient()
    fsm = _make_fsm(ctrl, detector, vlm)

    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    state = fsm.step(frame, now=1.0)

    assert state == BotState.UI_DISPATCH
    assert ctrl.backs == 1
    assert ctrl.taps == []
    assert detector.calls == 0
    assert vlm.calls == 0
    assert fsm.stats["safety_blocks"] == 1
    assert fsm.stats["ui_tree_hits"] == 1


def test_fsm_l0_ui_tree_taps_safe_dismiss_center_and_skips_ocr() -> None:
    ctrl = _FakeHttpController(
        ui_nodes=[
            {"text": "跳过广告", "contentDescription": "", "x": 640, "y": 110, "left": 600, "top": 80, "right": 680, "bottom": 140}
        ]
    )
    detector = _SpyUiDetector()
    vlm = _SpyVlmClient()
    fsm = _make_fsm(ctrl, detector, vlm)

    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    state = fsm.step(frame, now=1.0)

    assert state == BotState.UI_DISPATCH
    assert ctrl.taps == [(640, 110)]
    assert ctrl.backs == 0
    assert detector.calls == 0
    assert fsm.stats["ui_tree_hits"] == 1
    assert fsm.stats["safety_blocks"] == 0


def test_fsm_l0_empty_ui_tree_falls_through_to_l1_l2_detector() -> None:
    ctrl = _FakeHttpController(ui_nodes=[])
    fallback = UiAction(action="tap", point=(360, 800), source="template", label="continue")
    detector = _SpyUiDetector(fallback_action=fallback)
    vlm = _SpyVlmClient()
    fsm = _make_fsm(ctrl, detector, vlm)

    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    fsm.step(frame, now=1.0)

    assert ctrl.ui_tree_calls == 1
    assert detector.calls == 1
    assert ctrl.taps == [(360, 800)]
    assert fsm.stats["ui_tree_hits"] == 0
