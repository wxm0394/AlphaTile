"""Offline unit tests for config_loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config_loader import load_config, normalize_config


def test_normalize_empty_config_applies_defaults() -> None:
    cfg = normalize_config({})
    assert cfg["device"]["stream_backend"] == "auto"
    assert cfg["device"]["screenshot_method"] == "exec_out"
    assert cfg["board"]["grid_rows"] == 9
    assert cfg["board"]["grid_cols"] == 7
    assert cfg["vision"]["match_threshold"] == pytest.approx(0.60)
    assert cfg["vision"]["center_crop_ratio"] == pytest.approx(0.60)
    assert cfg["solver"]["allow_swap_empty"] is False


def test_legacy_templates_match_threshold_backfills_vision() -> None:
    cfg = normalize_config({"templates": {"match_threshold": 0.77}})
    assert cfg["vision"]["match_threshold"] == pytest.approx(0.77)
    assert cfg["templates"]["match_threshold"] == pytest.approx(0.77)


def test_vision_match_threshold_overrides_legacy_templates_threshold() -> None:
    cfg = normalize_config(
        {
            "vision": {"match_threshold": 0.85, "center_crop_ratio": 0.55},
            "templates": {"match_threshold": 0.60},
        }
    )
    assert cfg["vision"]["match_threshold"] == pytest.approx(0.85)
    assert cfg["templates"]["match_threshold"] == pytest.approx(0.85)
    assert cfg["vision"]["center_crop_ratio"] == pytest.approx(0.55)


def test_invalid_stream_backend_raises() -> None:
    with pytest.raises(ValueError, match="stream_backend"):
        normalize_config({"device": {"stream_backend": "invalid"}})


def test_invalid_board_roi_raises() -> None:
    with pytest.raises(ValueError, match="board_bottom_right"):
        normalize_config(
            {
                "board": {
                    "board_top_left": [500, 500],
                    "board_bottom_right": [400, 600],
                }
            }
        )


def test_invalid_threshold_or_ratio_raises() -> None:
    with pytest.raises(ValueError, match="match_threshold"):
        normalize_config({"vision": {"match_threshold": 1.5}})
    with pytest.raises(ValueError, match="center_crop_ratio"):
        normalize_config({"vision": {"center_crop_ratio": 0.0}})


def test_load_repo_config_json(tmp_path: Path) -> None:
    repo_cfg = load_config("config.json")
    assert repo_cfg["board"]["grid_rows"] == 9
    assert repo_cfg["board"]["grid_cols"] == 7
    assert repo_cfg["device"]["stream_backend"] == "auto"

    custom_path = tmp_path / "custom.json"
    custom_path.write_text(
        json.dumps({"device": {"stream_backend": "adb"}, "solver": {"allow_swap_empty": True}}),
        encoding="utf-8",
    )
    custom_cfg = load_config(custom_path)
    assert custom_cfg["device"]["stream_backend"] == "adb"
    assert custom_cfg["solver"]["allow_swap_empty"] is True
