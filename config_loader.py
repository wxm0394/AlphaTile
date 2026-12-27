"""Unified configuration loader and validator for AlphaTile.

Normalizes legacy keys (e.g. ``templates.match_threshold``) into a consistent
schema shared across DeviceController, VisionEngine, LogicSolver, auto_setup,
and main_bot.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "device": {
        "serial": "",
        "adb_path": "adb",
        "screenshot_method": "exec_out",
        "stream_backend": "auto",
    },
    "screen": {
        "width": 720,
        "height": 1600,
    },
    "board": {
        "grid_rows": 9,
        "grid_cols": 7,
        "board_top_left": [10, 540],
        "board_bottom_right": [710, 1350],
    },
    "vision": {
        "match_threshold": 0.60,
        "center_crop_ratio": 0.60,
    },
    "solver": {
        "allow_swap_empty": False,
    },
    "timing": {
        "swipe_duration_ms": 120,
        "swipe_duration_jitter_ms": [40, 160],
        "action_delay_sec": [0.2, 0.8],
        "swipe_duration_range_ms": [280, 450],
        "coordinate_jitter_px": 5,
        "post_swipe_wait_sec": [1.0, 1.5],
        "dead_board_wait_sec": 1.0,
        "invalid_board_wait_sec": 1.0,
        "min_valid_tile_ratio": 0.15,
    },
    "templates": {
        "dir": "templates",
        "match_threshold": 0.60,
        "buttons": {
            "continue": "templates/continue.png",
            "close": "templates/close.png",
            "restart": "templates/restart.png",
        },
    },
    "debug": {
        "enabled": True,
        "save_dir": "debug_output",
    },
}

VALID_SCREENSHOT_METHODS = {"exec_out", "adbutils"}
VALID_STREAM_BACKENDS = {"auto", "scrcpy", "adb"}


def _validate_pair(
    value: Any,
    name: str,
    *,
    as_int: bool = False,
    allow_zero: bool = False,
) -> list[int] | list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a two-element [min, max] list")
    caster = int if as_int else float
    low, high = caster(value[0]), caster(value[1])
    if allow_zero:
        if low < 0 or high < low:
            raise ValueError(f"{name} must satisfy 0 <= min <= max, got {[low, high]}")
    else:
        if low <= 0 or high < low:
            raise ValueError(f"{name} must satisfy 0 < min <= max, got {[low, high]}")
    return [low, high]


def _validate_point(value: Any, name: str) -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a two-element [x, y] coordinate")
    return [int(value[0]), int(value[1])]


def normalize_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize a raw configuration dictionary."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a JSON object")

    cfg = copy.deepcopy(DEFAULT_CONFIG)

    # Device
    raw_device = raw.get("device", {})
    if not isinstance(raw_device, dict):
        raise ValueError("device section must be an object")
    screenshot_method = str(
        raw_device.get("screenshot_method", cfg["device"]["screenshot_method"])
    ).strip()
    if screenshot_method not in VALID_SCREENSHOT_METHODS:
        raise ValueError(
            f"device.screenshot_method must be one of {sorted(VALID_SCREENSHOT_METHODS)}, "
            f"got {screenshot_method!r}"
        )
    stream_backend = str(
        raw_device.get("stream_backend", cfg["device"]["stream_backend"])
    ).strip().lower()
    if stream_backend not in VALID_STREAM_BACKENDS:
        raise ValueError(
            f"device.stream_backend must be one of {sorted(VALID_STREAM_BACKENDS)}, "
            f"got {stream_backend!r}"
        )
    cfg["device"] = {
        "serial": str(raw_device.get("serial") or "").strip(),
        "adb_path": str(raw_device.get("adb_path") or "adb").strip() or "adb",
        "screenshot_method": screenshot_method,
        "stream_backend": stream_backend,
    }

    # Screen
    raw_screen = raw.get("screen", {})
    width = int(raw_screen.get("width", cfg["screen"]["width"]))
    height = int(raw_screen.get("height", cfg["screen"]["height"]))
    if width <= 0 or height <= 0:
        raise ValueError("screen.width and screen.height must be positive integers")
    cfg["screen"] = {"width": width, "height": height}

    # Board
    raw_board = raw.get("board", {})
    rows = int(raw_board.get("grid_rows", cfg["board"]["grid_rows"]))
    cols = int(raw_board.get("grid_cols", cfg["board"]["grid_cols"]))
    if rows <= 0 or cols <= 0:
        raise ValueError("board.grid_rows and board.grid_cols must be positive integers")
    top_left = _validate_point(
        raw_board.get("board_top_left", cfg["board"]["board_top_left"]),
        "board.board_top_left",
    )
    bottom_right = _validate_point(
        raw_board.get("board_bottom_right", cfg["board"]["board_bottom_right"]),
        "board.board_bottom_right",
    )
    if bottom_right[0] <= top_left[0] or bottom_right[1] <= top_left[1]:
        raise ValueError("board.board_bottom_right must be right and below board.board_top_left")
    cfg["board"] = {
        "grid_rows": rows,
        "grid_cols": cols,
        "board_top_left": top_left,
        "board_bottom_right": bottom_right,
    }

    # Vision + Templates (unify match_threshold across legacy templates.* and vision.*)
    raw_vision = raw.get("vision", {})
    raw_templates = raw.get("templates", {})
    if "match_threshold" in raw_vision:
        match_threshold = float(raw_vision["match_threshold"])
    elif "match_threshold" in raw_templates:
        match_threshold = float(raw_templates["match_threshold"])
    else:
        match_threshold = float(cfg["vision"]["match_threshold"])
    if not (0.0 <= match_threshold <= 1.0):
        raise ValueError(f"vision.match_threshold must be in [0, 1], got {match_threshold}")

    center_crop_ratio = float(
        raw_vision.get("center_crop_ratio", cfg["vision"]["center_crop_ratio"])
    )
    if not (0.0 < center_crop_ratio <= 1.0):
        raise ValueError(
            f"vision.center_crop_ratio must be in (0, 1], got {center_crop_ratio}"
        )

    cfg["vision"] = {
        "match_threshold": match_threshold,
        "center_crop_ratio": center_crop_ratio,
    }

    buttons = dict(cfg["templates"]["buttons"])
    if isinstance(raw_templates.get("buttons"), dict):
        buttons.update(raw_templates["buttons"])
    cfg["templates"] = {
        "dir": str(raw_templates.get("dir", cfg["templates"]["dir"])),
        "match_threshold": match_threshold,
        "buttons": buttons,
    }

    # Solver
    raw_solver = raw.get("solver", {})
    cfg["solver"] = {
        "allow_swap_empty": bool(
            raw_solver.get("allow_swap_empty", cfg["solver"]["allow_swap_empty"])
        ),
    }

    # Timing
    raw_timing = raw.get("timing", {})
    swipe_duration_ms = int(
        raw_timing.get("swipe_duration_ms", cfg["timing"]["swipe_duration_ms"])
    )
    if swipe_duration_ms <= 0:
        raise ValueError("timing.swipe_duration_ms must be > 0")
    coordinate_jitter_px = int(
        raw_timing.get("coordinate_jitter_px", cfg["timing"]["coordinate_jitter_px"])
    )
    if coordinate_jitter_px < 0:
        raise ValueError("timing.coordinate_jitter_px must be >= 0")
    dead_board_wait_sec = float(
        raw_timing.get("dead_board_wait_sec", cfg["timing"]["dead_board_wait_sec"])
    )
    invalid_board_wait_sec = float(
        raw_timing.get("invalid_board_wait_sec", cfg["timing"]["invalid_board_wait_sec"])
    )
    if dead_board_wait_sec < 0 or invalid_board_wait_sec < 0:
        raise ValueError("wait durations must be >= 0")
    min_valid_tile_ratio = float(
        raw_timing.get("min_valid_tile_ratio", cfg["timing"]["min_valid_tile_ratio"])
    )
    if not (0.0 < min_valid_tile_ratio <= 1.0):
        raise ValueError(
            f"timing.min_valid_tile_ratio must be in (0, 1], got {min_valid_tile_ratio}"
        )

    cfg["timing"] = {
        "swipe_duration_ms": swipe_duration_ms,
        "swipe_duration_jitter_ms": _validate_pair(
            raw_timing.get("swipe_duration_jitter_ms", cfg["timing"]["swipe_duration_jitter_ms"]),
            "timing.swipe_duration_jitter_ms",
            as_int=True,
            allow_zero=True,
        ),
        "action_delay_sec": _validate_pair(
            raw_timing.get("action_delay_sec", cfg["timing"]["action_delay_sec"]),
            "timing.action_delay_sec",
            as_int=False,
            allow_zero=True,
        ),
        "swipe_duration_range_ms": _validate_pair(
            raw_timing.get("swipe_duration_range_ms", cfg["timing"]["swipe_duration_range_ms"]),
            "timing.swipe_duration_range_ms",
            as_int=True,
            allow_zero=False,
        ),
        "coordinate_jitter_px": coordinate_jitter_px,
        "post_swipe_wait_sec": _validate_pair(
            raw_timing.get("post_swipe_wait_sec", cfg["timing"]["post_swipe_wait_sec"]),
            "timing.post_swipe_wait_sec",
            as_int=False,
            allow_zero=True,
        ),
        "dead_board_wait_sec": dead_board_wait_sec,
        "invalid_board_wait_sec": invalid_board_wait_sec,
        "min_valid_tile_ratio": min_valid_tile_ratio,
    }

    # Debug
    raw_debug = raw.get("debug", {})
    cfg["debug"] = {
        "enabled": bool(raw_debug.get("enabled", cfg["debug"]["enabled"])),
        "save_dir": str(raw_debug.get("save_dir", cfg["debug"]["save_dir"])),
    }

    return cfg


def load_config(config_path: str | Path = "config.json") -> dict[str, Any]:
    """Read and normalize config.json."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return normalize_config(raw)
