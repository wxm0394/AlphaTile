"""Unified configuration loader and validator for AlphaTile.

Normalizes legacy keys (e.g. ``templates.match_threshold``) and Phase 5
settings (stabilizer, UI detector, VLM fallback, safety guard, FSM) into a
consistent schema shared across all modules.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from safety_guard import DEFAULT_BLOCKED_KEYWORDS, DEFAULT_SAFE_DISMISS_KEYWORDS
from ui_detector import DEFAULT_BUTTON_PRIORITY, DEFAULT_OCR_KEYWORDS

DEFAULT_CONFIG: dict[str, Any] = {
    "device": {
        "transport": "adb",
        "phone_ip": "",
        "http_port": 8765,
        "http_token": "",
        "http_timeout_sec": 3.0,
        "serial": "",
        "adb_path": "adb",
        "screenshot_method": "exec_out",
        "stream_backend": "auto",
        "hid_port": "/dev/ttyUSB0",
        "hid_baudrate": 115200,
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
        "classifier_backend": "auto",
        "onnx_model_path": "models/tile_classifier.onnx",
        "onnx_labels_path": "",
        "onnx_confidence_threshold": 0.75,
    },
    "solver": {
        "allow_swap_empty": False,
        "search_depth": 2,
        "cascade_weight": 1.25,
        "ply2_discount": 0.50,
        "max_cascade_depth": 4,
        "ply2_top_k": 12,
    },
    "stabilizer": {
        "enabled": True,
        "mad_threshold": 3.0,
        "required_stable_frames": 2,
        "max_settle_sec": 4.0,
    },
    "ui": {
        "template_dir": "templates/ui",
        "template_threshold": 0.80,
        "template_scales": [0.9, 1.0, 1.1],
        "button_priority": list(DEFAULT_BUTTON_PRIORITY),
        "ocr_enabled": True,
        "ocr_keywords": list(DEFAULT_OCR_KEYWORDS),
        "ocr_min_score": 0.60,
    },
    "vlm": {
        "enabled": False,
        "base_url": "",
        "model": "",
        "api_key": "",
        "api_key_env": "ALPHATILE_VLM_API_KEY",
        "timeout_sec": 15.0,
        "cooldown_sec": 5.0,
        "max_calls_per_hour": 60,
        "max_image_side": 720,
        "jpeg_quality": 75,
    },
    "safety": {
        "blocked_keywords": list(DEFAULT_BLOCKED_KEYWORDS),
        "safe_dismiss_keywords": list(DEFAULT_SAFE_DISMISS_KEYWORDS),
        "min_vlm_confidence": 0.70,
    },
    "fsm": {
        "vlm_trigger_invalid_frames": 3,
        "max_ui_retries": 5,
        "pause_on_escalation": True,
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

VALID_TRANSPORTS = {"adb", "http", "hid"}
VALID_SCREENSHOT_METHODS = {"exec_out", "adbutils"}
VALID_STREAM_BACKENDS = {"auto", "scrcpy", "adb"}
VALID_CLASSIFIER_BACKENDS = {"auto", "hsv", "onnx"}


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
    transport = str(
        raw_device.get("transport", cfg["device"]["transport"])
    ).strip().lower()
    if transport not in VALID_TRANSPORTS:
        raise ValueError(
            f"device.transport must be one of {sorted(VALID_TRANSPORTS)}, got {transport!r}"
        )
    http_port = int(raw_device.get("http_port", cfg["device"]["http_port"]))
    if not (1 <= http_port <= 65535):
        raise ValueError(f"device.http_port must be in 1..65535, got {http_port}")
    http_timeout_sec = float(
        raw_device.get("http_timeout_sec", cfg["device"]["http_timeout_sec"])
    )
    if http_timeout_sec <= 0:
        raise ValueError(f"device.http_timeout_sec must be > 0, got {http_timeout_sec}")
    hid_port = str(raw_device.get("hid_port") or cfg["device"]["hid_port"]).strip()
    hid_baudrate = int(raw_device.get("hid_baudrate", cfg["device"]["hid_baudrate"]))
    if hid_baudrate <= 0:
        raise ValueError(f"device.hid_baudrate must be > 0, got {hid_baudrate}")
    cfg["device"] = {
        "transport": transport,
        "phone_ip": str(raw_device.get("phone_ip") or "").strip(),
        "http_port": http_port,
        "http_token": str(raw_device.get("http_token") or "").strip(),
        "http_timeout_sec": http_timeout_sec,
        "serial": str(raw_device.get("serial") or "").strip(),
        "adb_path": str(raw_device.get("adb_path") or "adb").strip() or "adb",
        "screenshot_method": screenshot_method,
        "stream_backend": stream_backend,
        "hid_port": hid_port,
        "hid_baudrate": hid_baudrate,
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

    # Vision + Templates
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

    classifier_backend = str(
        raw_vision.get("classifier_backend", cfg["vision"]["classifier_backend"])
    ).strip().lower()
    if classifier_backend not in VALID_CLASSIFIER_BACKENDS:
        raise ValueError(
            f"vision.classifier_backend must be one of {sorted(VALID_CLASSIFIER_BACKENDS)}, "
            f"got {classifier_backend!r}"
        )
    onnx_conf = float(
        raw_vision.get("onnx_confidence_threshold", cfg["vision"]["onnx_confidence_threshold"])
    )
    if not (0.0 <= onnx_conf <= 1.0):
        raise ValueError(f"vision.onnx_confidence_threshold must be in [0, 1], got {onnx_conf}")

    cfg["vision"] = {
        "match_threshold": match_threshold,
        "center_crop_ratio": center_crop_ratio,
        "classifier_backend": classifier_backend,
        "onnx_model_path": str(
            raw_vision.get("onnx_model_path", cfg["vision"]["onnx_model_path"])
        ).strip(),
        "onnx_labels_path": str(
            raw_vision.get("onnx_labels_path", cfg["vision"]["onnx_labels_path"])
        ).strip(),
        "onnx_confidence_threshold": onnx_conf,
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
    search_depth = int(raw_solver.get("search_depth", cfg["solver"]["search_depth"]))
    if search_depth not in (1, 2):
        raise ValueError(f"solver.search_depth must be 1 or 2, got {search_depth}")
    cascade_weight = float(raw_solver.get("cascade_weight", cfg["solver"]["cascade_weight"]))
    if cascade_weight < 0:
        raise ValueError("solver.cascade_weight must be >= 0")
    ply2_discount = float(raw_solver.get("ply2_discount", cfg["solver"]["ply2_discount"]))
    if not (0.0 <= ply2_discount <= 1.0):
        raise ValueError("solver.ply2_discount must be in [0, 1]")
    max_cascade_depth = int(
        raw_solver.get("max_cascade_depth", cfg["solver"]["max_cascade_depth"])
    )
    ply2_top_k = int(raw_solver.get("ply2_top_k", cfg["solver"]["ply2_top_k"]))
    if max_cascade_depth < 0 or ply2_top_k < 0:
        raise ValueError("solver.max_cascade_depth and ply2_top_k must be >= 0")
    cfg["solver"] = {
        "allow_swap_empty": bool(
            raw_solver.get("allow_swap_empty", cfg["solver"]["allow_swap_empty"])
        ),
        "search_depth": search_depth,
        "cascade_weight": cascade_weight,
        "ply2_discount": ply2_discount,
        "max_cascade_depth": max_cascade_depth,
        "ply2_top_k": ply2_top_k,
    }

    # Stabilizer
    raw_stab = raw.get("stabilizer", {})
    mad_threshold = float(raw_stab.get("mad_threshold", cfg["stabilizer"]["mad_threshold"]))
    required_stable_frames = int(
        raw_stab.get("required_stable_frames", cfg["stabilizer"]["required_stable_frames"])
    )
    max_settle_sec = float(raw_stab.get("max_settle_sec", cfg["stabilizer"]["max_settle_sec"]))
    if mad_threshold < 0 or required_stable_frames < 0 or max_settle_sec < 0:
        raise ValueError("stabilizer parameters must be >= 0")
    cfg["stabilizer"] = {
        "enabled": bool(raw_stab.get("enabled", cfg["stabilizer"]["enabled"])),
        "mad_threshold": mad_threshold,
        "required_stable_frames": required_stable_frames,
        "max_settle_sec": max_settle_sec,
    }

    # UI detector
    raw_ui = raw.get("ui", {})
    template_threshold = float(
        raw_ui.get("template_threshold", cfg["ui"]["template_threshold"])
    )
    ocr_min_score = float(raw_ui.get("ocr_min_score", cfg["ui"]["ocr_min_score"]))
    if not (0.0 <= template_threshold <= 1.0) or not (0.0 <= ocr_min_score <= 1.0):
        raise ValueError("ui thresholds must be in [0, 1]")
    scales = [float(s) for s in raw_ui.get("template_scales", cfg["ui"]["template_scales"])]
    if not scales or any(s <= 0 for s in scales):
        raise ValueError("ui.template_scales must contain positive floats")
    cfg["ui"] = {
        "template_dir": str(raw_ui.get("template_dir", cfg["ui"]["template_dir"])),
        "template_threshold": template_threshold,
        "template_scales": scales,
        "button_priority": [
            str(x) for x in raw_ui.get("button_priority", cfg["ui"]["button_priority"])
        ],
        "ocr_enabled": bool(raw_ui.get("ocr_enabled", cfg["ui"]["ocr_enabled"])),
        "ocr_keywords": [str(x) for x in raw_ui.get("ocr_keywords", cfg["ui"]["ocr_keywords"])],
        "ocr_min_score": ocr_min_score,
    }

    # VLM fallback
    raw_vlm = raw.get("vlm", {})
    cfg["vlm"] = {
        "enabled": bool(raw_vlm.get("enabled", cfg["vlm"]["enabled"])),
        "base_url": str(raw_vlm.get("base_url", cfg["vlm"]["base_url"])).strip(),
        "model": str(raw_vlm.get("model", cfg["vlm"]["model"])).strip(),
        "api_key": str(raw_vlm.get("api_key", cfg["vlm"]["api_key"])).strip(),
        "api_key_env": str(raw_vlm.get("api_key_env", cfg["vlm"]["api_key_env"])).strip(),
        "timeout_sec": float(raw_vlm.get("timeout_sec", cfg["vlm"]["timeout_sec"])),
        "cooldown_sec": float(raw_vlm.get("cooldown_sec", cfg["vlm"]["cooldown_sec"])),
        "max_calls_per_hour": int(
            raw_vlm.get("max_calls_per_hour", cfg["vlm"]["max_calls_per_hour"])
        ),
        "max_image_side": int(raw_vlm.get("max_image_side", cfg["vlm"]["max_image_side"])),
        "jpeg_quality": int(raw_vlm.get("jpeg_quality", cfg["vlm"]["jpeg_quality"])),
    }

    # Safety guard
    raw_safety = raw.get("safety", {})
    min_vlm_conf = float(
        raw_safety.get("min_vlm_confidence", cfg["safety"]["min_vlm_confidence"])
    )
    if not (0.0 <= min_vlm_conf <= 1.0):
        raise ValueError("safety.min_vlm_confidence must be in [0, 1]")
    cfg["safety"] = {
        "blocked_keywords": [
            str(x) for x in raw_safety.get("blocked_keywords", cfg["safety"]["blocked_keywords"])
        ],
        "safe_dismiss_keywords": [
            str(x)
            for x in raw_safety.get(
                "safe_dismiss_keywords", cfg["safety"]["safe_dismiss_keywords"]
            )
        ],
        "min_vlm_confidence": min_vlm_conf,
    }

    # FSM
    raw_fsm = raw.get("fsm", {})
    vlm_trigger = int(
        raw_fsm.get("vlm_trigger_invalid_frames", cfg["fsm"]["vlm_trigger_invalid_frames"])
    )
    max_retries = int(raw_fsm.get("max_ui_retries", cfg["fsm"]["max_ui_retries"]))
    if vlm_trigger < 1 or max_retries < 1:
        raise ValueError("fsm thresholds must be >= 1")
    cfg["fsm"] = {
        "vlm_trigger_invalid_frames": vlm_trigger,
        "max_ui_retries": max_retries,
        "pause_on_escalation": bool(
            raw_fsm.get("pause_on_escalation", cfg["fsm"]["pause_on_escalation"])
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
