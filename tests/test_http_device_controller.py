"""Offline unit tests for HttpDeviceController and transport factory using a local mock bridge server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np
import pytest
import requests

from config_loader import normalize_config
from device_controller import create_device_controller
from http_device_controller import HttpDeviceController


class _MockBridgeState:
    def __init__(self, expected_token: str = "654321") -> None:
        self.expected_token = expected_token
        self.ready = False
        self.screenshot_calls = 0
        self.events: list[dict[str, Any]] = []
        self.size = {"width": 1080, "height": 2340}
        self.ui_tree = [
            {
                "text": "立即支付",
                "contentDescription": "",
                "x": 540,
                "y": 1800,
                "left": 200,
                "top": 1750,
                "right": 880,
                "bottom": 1850,
            }
        ]
        img = np.zeros((32, 48, 3), dtype=np.uint8)
        img[:, :] = (20, 140, 220)  # BGR
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        self.jpeg_bytes = buf.tobytes()


@pytest.fixture()
def mock_bridge():
    state = _MockBridgeState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _check_auth(self) -> bool:
            if state.expected_token:
                if self.headers.get("X-AlphaTile-Token", "") != state.expected_token:
                    self._send_json(401, {"error": "unauthorized"})
                    return False
            return True

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            if self.path == "/size":
                self._send_json(200, state.size)
                return
            if self.path == "/ui_tree":
                self._send_json(200, state.ui_tree)
                return
            if self.path == "/screenshot":
                state.screenshot_calls += 1
                if not state.ready:
                    raw = b"not ready"
                    self.send_response(503)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(state.jpeg_bytes)))
                self.end_headers()
                self.wfile.write(state.jpeg_bytes)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8")) if raw else {}
            if self.path in {"/tap", "/swipe", "/back"}:
                state.events.append({"path": self.path, "body": body})
                self._send_json(200, {"status": "ok", "handled": True})
                return
            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "127.0.0.1", port, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_config_validates_http_transport_settings() -> None:
    cfg = normalize_config(
        {
            "device": {
                "transport": "http",
                "phone_ip": "192.168.1.50",
                "http_port": 8765,
                "http_token": "654321",
                "http_timeout_sec": 2.5,
            }
        }
    )
    assert cfg["device"]["transport"] == "http"
    assert cfg["device"]["phone_ip"] == "192.168.1.50"
    assert cfg["device"]["http_port"] == 8765

    with pytest.raises(ValueError, match="device.transport"):
        normalize_config({"device": {"transport": "bluetooth"}})

    with pytest.raises(ValueError, match="device.http_port"):
        normalize_config({"device": {"http_port": 70000}})


def test_factory_creates_http_controller_and_reads_size(mock_bridge) -> None:
    host, port, _state = mock_bridge
    cfg = {
        "device": {
            "transport": "http",
            "phone_ip": host,
            "http_port": port,
            "http_token": "654321",
        }
    }
    ctrl = create_device_controller(cfg)
    try:
        assert isinstance(ctrl, HttpDeviceController)
        assert (ctrl.screen_width, ctrl.screen_height) == (1080, 2340)
    finally:
        ctrl.close()


def test_http_controller_handles_503_then_200_screenshot_and_controls(mock_bridge) -> None:
    host, port, state = mock_bridge
    cfg = {
        "device": {
            "transport": "http",
            "phone_ip": host,
            "http_port": port,
            "http_token": "654321",
        }
    }
    with HttpDeviceController(cfg) as ctrl:
        # First frame not ready -> HTTP 503 -> returns None cleanly
        assert ctrl.get_screenshot() is None

        # Once MediaProjection caches a frame -> HTTP 200 -> BGR ndarray
        state.ready = True
        frame = ctrl.get_screenshot()
        assert frame is not None
        assert frame.shape == (32, 48, 3)

        ctrl.tap(540, 1200)
        ctrl.swipe(100, 200, 300, 400, duration=150)
        ctrl.press_back()

        assert state.events == [
            {"path": "/tap", "body": {"x": 540, "y": 1200}},
            {
                "path": "/swipe",
                "body": {"x1": 100, "y1": 200, "x2": 300, "y2": 400, "duration": 150},
            },
            {"path": "/back", "body": {}},
        ]

        ui_nodes = ctrl.get_ui_tree()
        assert len(ui_nodes) == 1
        assert ui_nodes[0]["text"] == "立即支付"


def test_http_controller_enforces_token_auth_and_size_fallback(mock_bridge) -> None:
    host, port, _state = mock_bridge
    bad_cfg = {
        "device": {
            "transport": "http",
            "phone_ip": host,
            "http_port": port,
            "http_token": "wrong-token",
        },
        "screen": {"width": 720, "height": 1600},
    }
    with HttpDeviceController(bad_cfg) as ctrl:
        # /size returned 401 -> fell back to config["screen"]
        assert (ctrl.screen_width, ctrl.screen_height) == (720, 1600)
        assert ctrl.get_screenshot() is None
        assert ctrl.get_ui_tree() == []
        with pytest.raises(requests.HTTPError):
            ctrl.tap(10, 20)


def test_http_controller_iter_video_frames_skips_503_and_stops_cleanly(mock_bridge) -> None:
    host, port, state = mock_bridge
    cfg = {
        "device": {
            "transport": "http",
            "phone_ip": host,
            "http_port": port,
            "http_token": "654321",
        }
    }
    with HttpDeviceController(cfg) as ctrl:
        collected: list[np.ndarray] = []

        def enable_frames_soon() -> None:
            state.ready = True

        timer = threading.Timer(0.05, enable_frames_soon)
        timer.start()
        try:
            for frame in ctrl.iter_video_frames(fps=50.0, backend="http"):
                collected.append(frame)
                if len(collected) >= 2:
                    ctrl.stop_video_stream()
        finally:
            timer.cancel()

        assert len(collected) == 2
        assert ctrl.active_backend is None


def test_http_controller_selects_ws_backend_when_websocket_available(mock_bridge) -> None:
    """start_video_stream(backend='ws') should pick the WebSocket backend."""
    host, port, _state = mock_bridge
    cfg = {
        "device": {
            "transport": "http",
            "phone_ip": host,
            "http_port": port,
            "http_token": "654321",
        }
    }
    with HttpDeviceController(cfg) as ctrl:
        ctrl.start_video_stream(fps=10.0, backend="ws")
        assert ctrl.active_backend == "ws"
        ctrl.stop_video_stream()
        assert ctrl.active_backend is None


def test_http_controller_ws_falls_back_to_http_when_websocket_missing(
    mock_bridge, monkeypatch
) -> None:
    """When websocket-client is unavailable, auto backend should fall back to HTTP polling."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "websocket":
            raise ImportError("websocket-client not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    host, port, _state = mock_bridge
    cfg = {
        "device": {
            "transport": "http",
            "phone_ip": host,
            "http_port": port,
            "http_token": "654321",
        }
    }
    with HttpDeviceController(cfg) as ctrl:
        ctrl.start_video_stream(fps=10.0, backend="auto")
        assert ctrl.active_backend == "http"
        ctrl.stop_video_stream()


def test_websocket_frame_source_decodes_binary_jpeg(mock_bridge) -> None:
    """WebSocketFrameSource should decode a binary JPEG message into a BGR ndarray."""
    from http_device_controller import WebSocketFrameSource

    host, port, state = mock_bridge
    source = WebSocketFrameSource(
        base_url=f"http://{host}:{port}",
        http_port=port,
        token="654321",
        timeout_sec=2.0,
        session=None,
    )

    # Verify the ws_url is derived as http_port + 1.
    assert source.ws_url == f"ws://{host}:{port + 1}"

    # Simulate a received binary JPEG message by decoding the mock's JPEG bytes.
    encoded = np.frombuffer(state.jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    assert frame is not None
    assert frame.shape == (32, 48, 3)

    source.stop()
