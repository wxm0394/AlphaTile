"""Wireless HTTP bridge controller matching DeviceController's interface.

Communicates with the Android Accessibility + MediaProjection bridge APK over
LAN HTTP (Keep-Alive) and high-FPS WebSocket binary JPEG push, eliminating
USB/ADB dependencies while keeping VisionEngine, LogicSolver, and
GameStateMachine completely unchanged.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from config_loader import load_config, normalize_config

__all__ = ["HttpDeviceController"]


class WebSocketFrameSource:
    """High-FPS binary JPEG frame source backed by the APK's WebSocket push.

    Connects to ``ws://<ip>:<http_port + 1>`` and decodes each binary JPEG
    message into a BGR uint8 ndarray. Falls back to HTTP polling when the
    ``websocket-client`` package is unavailable.
    """

    def __init__(
        self,
        base_url: str,
        http_port: int,
        token: str,
        timeout_sec: float,
        session: Any,
    ) -> None:
        self.ws_url = f"ws://{base_url.split('://', 1)[-1].split(':')[0]}:{http_port + 1}"
        self.token = token
        self.timeout_sec = timeout_sec
        self.session = session
        self._ws: Any = None
        self._stop_event = threading.Event()
        self._running = False

    def start(self) -> None:
        """Open the WebSocket connection (lazily, on first frame)."""
        self._stop_event.clear()
        self._running = True

    def iter_frames(self, fps: float = 10.0) -> Iterator[np.ndarray]:
        """Yield decoded BGR frames until ``stop()`` is called."""
        self.start()
        interval = 1.0 / float(fps)
        try:
            while not self._stop_event.is_set():
                started = time.monotonic()
                frame = self._recv_frame()
                if frame is not None:
                    yield frame
                elapsed = time.monotonic() - started
                remaining = interval - elapsed
                if remaining > 0:
                    self._stop_event.wait(timeout=remaining)
        finally:
            self.stop()

    def _recv_frame(self) -> np.ndarray | None:
        """Receive one binary JPEG message and decode it to BGR."""
        if self._ws is None:
            self._ws = self._connect()
            if self._ws is None:
                return None
        try:
            data = self._ws.recv()
        except Exception:
            self._close_ws()
            return None
        if not data:
            return None
        encoded = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return image

    def _connect(self) -> Any | None:
        """Open the WebSocket connection with token auth."""
        try:
            import websocket  # type: ignore
        except ImportError:
            return None
        try:
            header = {"X-AlphaTile-Token": self.token} if self.token else {}
            ws = websocket.create_connection(
                self.ws_url,
                timeout=self.timeout_sec,
                header=header,
            )
            return ws
        except Exception:
            return None

    def _close_ws(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None

    def stop(self) -> None:
        """Signal the frame loop to exit and close the WebSocket."""
        self._running = False
        self._stop_event.set()
        self._close_ws()


class HttpDeviceController:
    """HTTP-backed wireless device controller drop-in replacement for DeviceController."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path = "config.json",
        *,
        phone_ip: str | None = None,
        http_port: int | None = None,
        http_token: str | None = None,
        timeout_sec: float | None = None,
        session: Any | None = None,
    ) -> None:
        raw_cfg = config if config is not None else load_config(config_path)
        self.config = normalize_config(raw_cfg)
        dev_cfg = self.config["device"]

        self.phone_ip: str = (phone_ip if phone_ip is not None else dev_cfg["phone_ip"]).strip()
        if not self.phone_ip:
            raise ValueError(
                "device.phone_ip is required when device.transport='http'. "
                "Set it in config.json or pass --phone-ip."
            )

        self.http_port: int = int(http_port if http_port is not None else dev_cfg["http_port"])
        self.http_token: str = str(
            http_token if http_token is not None else dev_cfg["http_token"]
        )
        self.timeout_sec: float = float(
            timeout_sec if timeout_sec is not None else dev_cfg["http_timeout_sec"]
        )
        self.base_url: str = f"http://{self.phone_ip}:{self.http_port}"

        if session is not None:
            self.session = session
        else:
            try:
                import requests
            except ImportError as exc:
                raise RuntimeError(
                    "requests is required for HttpDeviceController. "
                    "Install it with `pip install requests`."
                ) from exc
            self.session = requests.Session()

        headers = {"Connection": "keep-alive"}
        if self.http_token:
            headers["X-AlphaTile-Token"] = self.http_token
        if hasattr(self.session, "headers"):
            self.session.headers.update(headers)

        self._stop_event = threading.Event()
        self._running = False
        self._active_backend: str | None = None
        self._ws_source: WebSocketFrameSource | None = None

        self.screen_width, self.screen_height = self._read_screen_size()

    @property
    def active_backend(self) -> str | None:
        return self._active_backend

    def _read_screen_size(self) -> tuple[int, int]:
        """Query physical resolution from GET /size, falling back to config.screen."""
        screen_cfg = self.config["screen"]
        fallback = (int(screen_cfg["width"]), int(screen_cfg["height"]))
        try:
            resp = self.session.get(f"{self.base_url}/size", timeout=self.timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            width = int(data["width"])
            height = int(data["height"])
            if width > 0 and height > 0:
                return width, height
        except Exception:
            pass
        return fallback

    def get_screenshot(self) -> np.ndarray | None:
        """Fetch latest cached JPEG frame from APK as BGR uint8 ndarray.

        Returns ``None`` when the bridge reports HTTP 503 (first frame not yet
        ready) or on transient network errors so the caller can retry cleanly.
        """
        try:
            resp = self.session.get(f"{self.base_url}/screenshot", timeout=self.timeout_sec)
            if resp.status_code == 503:
                return None
            resp.raise_for_status()
        except Exception:
            return None

        if not resp.content:
            return None
        encoded = np.frombuffer(resp.content, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return image

    def tap(self, x: int | float, y: int | float) -> None:
        """Send a synchronous tap gesture to POST /tap."""
        resp = self.session.post(
            f"{self.base_url}/tap",
            json={"x": int(x), "y": int(y)},
            timeout=max(self.timeout_sec, 5.0),
        )
        resp.raise_for_status()

    def swipe(
        self,
        x1: int | float,
        y1: int | float,
        x2: int | float,
        y2: int | float,
        duration: int = 120,
    ) -> None:
        """Send a synchronous swipe gesture (duration in ms) to POST /swipe."""
        resp = self.session.post(
            f"{self.base_url}/swipe",
            json={
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "duration": int(duration),
            },
            timeout=max(self.timeout_sec, 5.0),
        )
        resp.raise_for_status()

    def press_back(self) -> None:
        """Trigger Android GLOBAL_ACTION_BACK via POST /back."""
        resp = self.session.post(
            f"{self.base_url}/back",
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()

    def get_ui_tree(self) -> list[dict[str, Any]]:
        """Fetch visible AccessibilityNodeInfo text/description nodes via GET /ui_tree."""
        try:
            resp = self.session.get(f"{self.base_url}/ui_tree", timeout=self.timeout_sec)
            resp.raise_for_status()
            payload = resp.json()
            return payload if isinstance(payload, list) else []
        except Exception:
            return []

    def start_video_stream(self, fps: float = 10.0, backend: str | None = None) -> None:
        """Prepare the stoppable frame stream.

        Prefers the high-FPS WebSocket binary JPEG push (``ws://ip:port+1``)
        when ``websocket-client`` is installed; otherwise falls back to HTTP
        polling of ``GET /screenshot``.
        """
        if fps <= 0:
            raise ValueError("fps must be greater than zero")
        self._stop_event.clear()
        self._running = True

        chosen = (backend or "auto").strip().lower()
        if chosen in ("auto", "ws", "websocket"):
            try:
                import websocket  # noqa: F401
            except ImportError:
                chosen = "http"
            else:
                chosen = "ws"

        if chosen == "ws":
            self._ws_source = WebSocketFrameSource(
                base_url=self.base_url,
                http_port=self.http_port,
                token=self.http_token,
                timeout_sec=self.timeout_sec,
                session=self.session,
            )
            self._active_backend = "ws"
        else:
            self._ws_source = None
            self._active_backend = "http"

    def iter_video_frames(
        self,
        fps: float = 10.0,
        backend: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield BGR frames at up to ``fps`` until ``stop_video_stream()`` is called."""
        self.start_video_stream(fps=fps, backend=backend)
        if self._ws_source is not None:
            yield from self._ws_source.iter_frames(fps=fps)
            return

        interval = 1.0 / float(fps)
        try:
            while not self._stop_event.is_set():
                started = time.monotonic()
                frame = self.get_screenshot()
                if frame is not None:
                    yield frame
                elapsed = time.monotonic() - started
                remaining = interval - elapsed
                if remaining > 0:
                    self._stop_event.wait(timeout=remaining)
        finally:
            self.stop_video_stream()

    def stop_video_stream(self) -> None:
        """Signal the frame polling loop to exit cleanly."""
        self._running = False
        self._active_backend = None
        self._stop_event.set()
        if self._ws_source is not None:
            self._ws_source.stop()
            self._ws_source = None

    def close(self) -> None:
        """Stop streaming and close the underlying HTTP session."""
        self.stop_video_stream()
        if hasattr(self.session, "close"):
            self.session.close()

    def __enter__(self) -> HttpDeviceController:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
