"""ADB device control and dual-backend video streaming (Scrcpy + ADB screencap fallback).

Communication only: connect to Android, capture/stream frames, and send input.
Board recognition and game logic live elsewhere.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, List, Protocol, Tuple

import cv2
import numpy as np

from config_loader import load_config, normalize_config

__all__ = [
    "FrameSource",
    "ScrcpyFrameSource",
    "AdbScreencapFrameSource",
    "DeviceController",
    "create_device_controller",
    "load_config",
]


class FrameSource(Protocol):
    """Protocol for frame streaming backends."""

    def start(self, fps: float = 10.0) -> None: ...
    def iter_frames(self, fps: float = 10.0) -> Iterator[np.ndarray]: ...
    def stop(self) -> None: ...


class AdbScreencapFrameSource:
    """Rate-limited frame stream backed by repeated ADB screenshots.

    Requires no ``pyscrcpy`` installation and works cleanly alongside
    ``adbutils>=2.8.0``.
    """

    def __init__(self, capture_fn: Callable[[], np.ndarray]) -> None:
        self._capture_fn = capture_fn
        self._stop_event = threading.Event()
        self._running = False

    def start(self, fps: float = 10.0) -> None:
        if fps <= 0:
            raise ValueError("fps must be greater than zero")
        self._stop_event.clear()
        self._running = True

    def iter_frames(self, fps: float = 10.0) -> Iterator[np.ndarray]:
        self.start(fps=fps)
        interval = 1.0 / float(fps)
        try:
            while not self._stop_event.is_set():
                started = time.monotonic()
                frame = self._capture_fn()
                if frame is not None:
                    yield frame
                elapsed = time.monotonic() - started
                remaining = interval - elapsed
                if remaining > 0:
                    self._stop_event.wait(timeout=remaining)
        finally:
            self.stop()

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()


class ScrcpyFrameSource:
    """High-FPS frame stream backed by ``pyscrcpy``."""

    def __init__(self, device: Any) -> None:
        self._device = device
        self._scrcpy_client: Any | None = None
        self._scrcpy_worker: threading.Thread | None = None
        self._frame_condition = threading.Condition()
        self._latest_frame: np.ndarray | None = None
        self._frame_sequence = 0
        self._last_frame_time = 0.0
        self._frame_interval = 0.1

    @property
    def active_client(self) -> Any | None:
        return self._scrcpy_client

    def start(self, fps: float = 10.0) -> None:
        if fps <= 0:
            raise ValueError("fps must be greater than zero")
        if self._scrcpy_client is not None:
            raise RuntimeError("The Scrcpy stream is already running.")

        try:
            import pyscrcpy
        except ImportError as exc:
            raise ImportError(
                "Scrcpy streaming dependency (pyscrcpy) is not installed."
            ) from exc

        self._frame_interval = 1.0 / float(fps)
        self._last_frame_time = 0.0
        self._latest_frame = None
        self._frame_sequence = 0
        client = pyscrcpy.Client(device=self._device, max_fps=max(1, int(fps)))

        def on_frame(_client: Any, frame: np.ndarray | None) -> None:
            if frame is None:
                return
            now = time.monotonic()
            with self._frame_condition:
                if now - self._last_frame_time < self._frame_interval:
                    return
                image = np.asarray(frame)
                if image.ndim == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                elif image.ndim == 3 and image.shape[2] == 4:
                    image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
                elif image.ndim != 3 or image.shape[2] != 3:
                    return
                self._latest_frame = np.ascontiguousarray(image.copy())
                self._last_frame_time = now
                self._frame_sequence += 1
                self._frame_condition.notify_all()

        client.on_frame(on_frame)
        self._scrcpy_client = client
        try:
            self._scrcpy_worker = threading.Thread(
                target=client.start, kwargs={"threaded": True}, daemon=True
            )
            self._scrcpy_worker.start()
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if client.alive:
                    break
                if not self._scrcpy_worker.is_alive():
                    raise RuntimeError(
                        "Scrcpy client stopped before the video stream started."
                    )
                time.sleep(0.01)
            else:
                client.stop()
                self._scrcpy_worker.join(timeout=2.0)
                raise TimeoutError("Timed out while starting the Scrcpy video stream.")
        except Exception:
            self._scrcpy_client = None
            raise

    def iter_frames(self, fps: float = 10.0) -> Iterator[np.ndarray]:
        self.start(fps=fps)
        last_sequence = 0
        try:
            while self._scrcpy_client is not None:
                with self._frame_condition:
                    self._frame_condition.wait_for(
                        lambda: self._frame_sequence != last_sequence
                        or self._scrcpy_client is None,
                        timeout=1.0,
                    )
                    if self._scrcpy_client is None:
                        break
                    if self._frame_sequence == last_sequence:
                        continue
                    last_sequence = self._frame_sequence
                    frame = self._latest_frame
                if frame is not None:
                    yield frame
        finally:
            self.stop()

    def stop(self) -> None:
        client = self._scrcpy_client
        if client is None:
            return
        self._scrcpy_client = None
        with self._frame_condition:
            self._frame_condition.notify_all()
        client.stop()
        worker = self._scrcpy_worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=3.0)
        self._scrcpy_worker = None


class DeviceController:
    """Wrap one Android device connected through the local ADB server."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path = "config.json",
        *,
        adb_client: Any | None = None,
        device: Any | None = None,
        u2_device: Any | None = None,
    ) -> None:
        raw_cfg = config if config is not None else load_config(config_path)
        self.config = normalize_config(raw_cfg)
        device_cfg = self.config["device"]
        self.serial: str = device_cfg["serial"]
        self.adb_path: str = device_cfg["adb_path"]
        self.screenshot_method: str = device_cfg["screenshot_method"]
        self.stream_backend: str = device_cfg["stream_backend"]

        if device is not None:
            self.client = adb_client
            self.device = device
        else:
            if adb_client is None:
                try:
                    from adbutils import AdbClient
                except ImportError as exc:
                    raise RuntimeError(
                        "adbutils is required to connect to an Android device. "
                        "Install dependencies with `pip install -r requirements.txt`."
                    ) from exc
                self.client = AdbClient(host="127.0.0.1", port=5037)
            else:
                self.client = adb_client
            self.device = self._pick_device()

        self.serial = getattr(self.device, "serial", self.serial)

        if u2_device is not None:
            self.d = u2_device
        else:
            try:
                import uiautomator2 as u2
            except ImportError as exc:
                raise RuntimeError(
                    "uiautomator2 is required for touch input. "
                    "Install dependencies with `pip install -r requirements.txt`."
                ) from exc
            self.d = u2.connect(self.serial)

        # Apply U2 performance settings if available
        if hasattr(self.d, 'settings'):
            self.d.settings['operation_delay'] = (0, 0)
            self.d.settings['action_wait_timeout'] = 0.5
        self.screen_width, self.screen_height = self._read_screen_size()

        self._active_source: FrameSource | None = None
        self._active_backend: str | None = None

    @property
    def active_backend(self) -> str | None:
        return self._active_backend

    # ─── private helpers ────────────────────────────────────────────────

    def _ease_in_out(self, t: float) -> float:
        """Quadratic ease-in-out: t in [0,1] -> [0,1] with slow start and end."""
        if t < 0.0:
            t = 0.0
        if t > 1.0:
            t = 1.0
        return 2 * t * t if t < 0.5 else 1 - pow(-2 * t + 2, 2) / 2

    def _generate_bezier_curve(
        self,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        num_points: int = 15,
    ) -> List[Tuple[float, float]]:
        """Generate a quadratic Bezier curve with num_points sampled points.

        p0 = start, p1 = control, p2 = end
        """
        points: List[Tuple[float, float]] = []
        for i in range(num_points + 1):
            t = i / num_points
            # Quadratic Bezier: B(t) = (1-t)^2 * P0 + 2*(1-t)*t * P1 + t^2 * P2
            x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
            y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
            points.append((x, y))
        return points

    def _random_control_point(
        self,
        p0: Tuple[float, float],
        p2: Tuple[float, float],
        screen_width: int,
        screen_height: int,
    ) -> Tuple[float, float]:
        """Generate a random control point with horizontal/vertical offset.

        The control point is offset from the midpoint by a random amount
        within ±30% of screen width (horizontal) and ±20% (vertical),
        ensuring the curve has a natural arch.
        """
        mid_x = (p0[0] + p2[0]) / 2
        mid_y = (p0[1] + p2[1]) / 2

        offset_x = random.uniform(-screen_width * 0.3, screen_width * 0.3)
        offset_y = random.uniform(-screen_height * 0.2, screen_height * 0.2)

        # Clamp control point to reasonable area (avoid going off-screen)
        cx = max(0, min(screen_width, mid_x + offset_x))
        cy = max(0, min(screen_height, mid_y + offset_y))

        return (cx, cy)

    def _pick_device(self) -> Any:
        """Select by configured serial, or use the only online device.

        If the configured serial is a wireless address (IP:port) that is not
        currently online, attempt an automatic `adb connect` reconnection before
        giving up. This removes the need to manually re-run `adb connect` after
        the phone drops off the Wi-Fi network.
        """
        try:
            devices = self.client.device_list()
        except Exception as exc:
            raise RuntimeError(
                "Cannot connect to the ADB server. Start adb and enable USB or TCP/IP debugging."
            ) from exc

        if not devices:
            # No device online. If we have a wireless serial configured, try to
            # reconnect it automatically before failing.
            if self.serial and (self.serial.startswith("192.168.") or ":" in self.serial):
                if self._try_wireless_reconnect(self.serial):
                    devices = self.client.device_list()
                    for dev in devices:
                        if dev.serial == self.serial:
                            return dev
            raise RuntimeError(
                "No online Android device found. Connect it and check `adb devices`."
            )

        if self.serial:
            for dev in devices:
                if dev.serial == self.serial:
                    return dev
            # Configured serial not online. If it looks like a wireless address,
            # attempt an automatic reconnect.
            if self.serial.startswith("192.168.") or ":" in self.serial:
                if self._try_wireless_reconnect(self.serial):
                    devices = self.client.device_list()
                    for dev in devices:
                        if dev.serial == self.serial:
                            return dev
            online = ", ".join(dev.serial for dev in devices)
            raise RuntimeError(
                f"Configured serial={self.serial!r} is not online. Online devices: {online}"
            )

        if len(devices) > 1:
            online = ", ".join(dev.serial for dev in devices)
            raise RuntimeError(
                "More than one device is online; set device.serial in config.json. "
                f"Online devices: {online}"
            )
        return devices[0]

    def _try_wireless_reconnect(self, address: str) -> bool:
        """Attempt `adb connect` to a wireless address. Returns True on success."""
        try:
            cmd = [self.adb_path, "connect", address]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            out = (proc.stdout or "").lower()
            return "connected" in out or "already connected" in out
        except Exception:
            return False

    def _adb_base_cmd(self) -> list[str]:
        cmd = [self.adb_path]
        if self.serial:
            cmd.extend(["-s", self.serial])
        return cmd

    def _read_screen_size(self) -> tuple[int, int]:
        """Read the device resolution, falling back to config.screen."""
        screen_cfg = self.config["screen"]
        fallback = (int(screen_cfg["width"]), int(screen_cfg["height"]))
        try:
            raw = self.device.shell("wm size")
        except Exception:
            return fallback

        if not isinstance(raw, str):
            return fallback
        override = re.search(r"Override size:\s*(\d+)x(\d+)", raw)
        physical = re.search(r"Physical size:\s*(\d+)x(\d+)", raw)
        match = override or physical
        if not match:
            return fallback
        return int(match.group(1)), int(match.group(2))

    def get_screenshot(self) -> np.ndarray:
        """Capture a single screen as an OpenCV BGR uint8 array (H, W, 3)."""
        if self.screenshot_method == "adbutils":
            return self._screenshot_via_adbutils()
        try:
            return self._screenshot_via_exec_out()
        except RuntimeError:
            return self._screenshot_via_adbutils()

    def _screenshot_via_exec_out(self) -> np.ndarray:
        """Capture via `adb exec-out screencap -p`, without writing a file."""
        cmd = self._adb_base_cmd() + ["exec-out", "screencap", "-p"]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(err or "exec-out screencap failed")

        encoded = np.frombuffer(proc.stdout, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("Screenshot decode failed: response is not a valid PNG.")
        return image

    def _screenshot_via_adbutils(self) -> np.ndarray:
        """Capture with adbutils, which returns a PIL RGB/RGBA image."""
        pil_image = self.device.screenshot()
        rgb = np.asarray(pil_image)
        if rgb.ndim != 3:
            raise RuntimeError(f"Unexpected screenshot shape: {rgb.shape}")
        if rgb.shape[2] == 4:
            return cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGR)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def _build_frame_source(self, backend: str | None = None) -> tuple[str, FrameSource]:
        chosen = (backend or self.stream_backend or "auto").strip().lower()
        if chosen not in {"auto", "scrcpy", "adb"}:
            raise ValueError(f"Unsupported stream backend: {chosen!r}")

        if chosen == "adb":
            return "adb", AdbScreencapFrameSource(self.get_screenshot)

        if chosen == "scrcpy":
            return "scrcpy", ScrcpyFrameSource(self.device)

        # auto: prefer pyscrcpy when available, otherwise fall back to ADB screencap
        try:
            import pyscrcpy  # noqa: F401
        except ImportError:
            print(
                "[DeviceController] pyscrcpy not installed; "
                "falling back to ADB screencap stream."
            )
            return "adb", AdbScreencapFrameSource(self.get_screenshot)
        return "scrcpy", ScrcpyFrameSource(self.device)

    def start_video_stream(self, fps: float = 10.0, backend: str | None = None) -> None:
        """Start the selected frame stream backend."""
        if self._active_source is not None:
            raise RuntimeError("A video stream is already running.")
        resolved_name, source = self._build_frame_source(backend=backend)
        try:
            source.start(fps=fps)
        except ImportError as exc:
            if (backend or self.stream_backend) == "auto":
                print(
                    "[DeviceController] pyscrcpy unavailable at start; "
                    "falling back to ADB screencap stream."
                )
                resolved_name = "adb"
                source = AdbScreencapFrameSource(self.get_screenshot)
                source.start(fps=fps)
            else:
                raise RuntimeError(
                    "Scrcpy streaming dependency is missing. Either install pyscrcpy "
                    "or set device.stream_backend='adb' (or 'auto') in config.json."
                ) from exc
        self._active_source = source
        self._active_backend = resolved_name

    def iter_video_frames(
        self,
        fps: float = 10.0,
        backend: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield fresh BGR frames at up to ``fps`` using Scrcpy or ADB fallback."""
        if fps <= 0:
            raise ValueError("fps must be greater than zero")
        if self._active_source is not None:
            raise RuntimeError("A video stream is already running.")

        resolved_name, source = self._build_frame_source(backend=backend)
        self._active_source = source
        self._active_backend = resolved_name
        try:
            yield from source.iter_frames(fps=fps)
        except ImportError as exc:
            if (backend or self.stream_backend) == "auto" and resolved_name == "scrcpy":
                print(
                    "[DeviceController] pyscrcpy unavailable; "
                    "falling back to ADB screencap stream."
                )
                fallback = AdbScreencapFrameSource(self.get_screenshot)
                self._active_source = fallback
                self._active_backend = "adb"
                yield from fallback.iter_frames(fps=fps)
            else:
                raise RuntimeError(
                    "Scrcpy streaming dependency is missing. Either install pyscrcpy "
                    "or set device.stream_backend='adb' (or 'auto') in config.json."
                ) from exc
        finally:
            self.stop_video_stream()

    def stop_video_stream(self) -> None:
        """Stop whichever frame source is currently active."""
        source = self._active_source
        self._active_source = None
        self._active_backend = None
        if source is not None:
            source.stop()

    def swipe(
        self,
        x1: int | float,
        y1: int | float,
        x2: int | float,
        y2: int | float,
        duration: int = 120,
    ) -> None:
        """Execute a swipe gesture using uiautomator2."""
        duration_s = max(0.01, float(duration) / 1000.0)
        self.d.swipe(int(x1), int(y1), int(x2), int(y2), duration_s)

    def tap(self, x: int | float, y: int | float) -> None:
        """Simulate a short tap through the uiautomator2 input driver."""
        self.d.click(int(x), int(y))

    def press_back(self) -> None:
        """Simulate pressing the Android system Back key via uiautomator2."""
        self.d.press("back")


def create_device_controller(
    config: dict[str, Any] | None = None,
    config_path: str | Path = "config.json",
) -> Any:
    """Instantiate DeviceController (ADB), HttpDeviceController (LAN APK bridge),
    or HidDeviceController (ESP32-S3 hardware HID touch stick)."""
    raw_cfg = config if config is not None else load_config(config_path)
    normalized = normalize_config(raw_cfg)
    transport = normalized["device"]["transport"]
    if transport == "http":
        from http_device_controller import HttpDeviceController

        return HttpDeviceController(normalized)
    if transport == "hid":
        from hid_device_controller import HidDeviceController

        return HidDeviceController(
            config=normalized,
            port_name=normalized["device"]["hid_port"],
            baudrate=normalized["device"]["hid_baudrate"],
        )
    return DeviceController(normalized)
