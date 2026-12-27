"""Offline unit tests for DeviceController dual-backend frame streaming."""

from __future__ import annotations

import builtins
import sys
from typing import Any

import numpy as np
import pytest

from device_controller import AdbScreencapFrameSource, DeviceController


class FakeAdbDevice:
    def __init__(self, serial: str = "fake-001", wm_size: str = "Physical size: 720x1600") -> None:
        self.serial = serial
        self._wm_size = wm_size

    def shell(self, cmd: str) -> str:
        if cmd == "wm size":
            return self._wm_size
        return ""

    def screenshot(self) -> np.ndarray:
        return np.full((16, 16, 3), 128, dtype=np.uint8)


class FakeU2Device:
    def __init__(self) -> None:
        self.swipes: list[tuple[int, int, int, int, float]] = []
        self.clicks: list[tuple[int, int]] = []

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration: float = 0.1) -> None:
        self.swipes.append((x1, y1, x2, y2, duration))

    def click(self, x: int, y: int) -> None:
        self.clicks.append((x, y))


def test_adb_screencap_frame_source_yields_frames_and_stops() -> None:
    frames = [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(3)]
    idx = 0

    def capture() -> np.ndarray:
        nonlocal idx
        out = frames[min(idx, len(frames) - 1)]
        idx += 1
        return out

    source = AdbScreencapFrameSource(capture)
    collected = []
    for frame in source.iter_frames(fps=1000.0):
        collected.append(frame)
        if len(collected) == 3:
            source.stop()
            break

    assert len(collected) == 3
    assert int(collected[0][0, 0, 0]) == 0
    assert int(collected[2][0, 0, 0]) == 2


def test_device_controller_auto_falls_back_to_adb_when_pyscrcpy_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pyscrcpy":
            raise ImportError("No module named 'pyscrcpy'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "pyscrcpy", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    u2_dev = FakeU2Device()
    ctrl = DeviceController(
        config={"device": {"stream_backend": "auto", "screenshot_method": "adbutils"}},
        device=FakeAdbDevice(wm_size="Physical size: 1080x2400\nOverride size: 720x1600"),
        u2_device=u2_dev,
    )
    assert (ctrl.screen_width, ctrl.screen_height) == (720, 1600)

    got = []
    for frame in ctrl.iter_video_frames(fps=1000.0):
        assert ctrl.active_backend == "adb"
        got.append(frame)
        if len(got) == 2:
            break

    assert len(got) == 2
    assert got[0].shape == (16, 16, 3)
    assert ctrl.active_backend is None


def test_explicit_scrcpy_backend_raises_clear_error_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pyscrcpy":
            raise ImportError("No module named 'pyscrcpy'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "pyscrcpy", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    ctrl = DeviceController(
        config={"device": {"stream_backend": "scrcpy"}},
        device=FakeAdbDevice(),
        u2_device=FakeU2Device(),
    )
    with pytest.raises(RuntimeError, match="stream_backend='adb'"):
        next(ctrl.iter_video_frames(fps=10.0))


def test_swipe_and_tap_convert_units() -> None:
    u2_dev = FakeU2Device()
    ctrl = DeviceController(
        config={},
        device=FakeAdbDevice(),
        u2_device=u2_dev,
    )
    ctrl.swipe(100.4, 200.9, 300.1, 200.2, duration=250)
    ctrl.tap(50.8, 60.2)

    assert u2_dev.swipes == [(100, 200, 300, 200, pytest.approx(0.25))]
    assert u2_dev.clicks == [(50, 60)]
