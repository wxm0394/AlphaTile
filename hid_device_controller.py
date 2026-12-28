"""ESP32-S3 Hardware HID Device Controller for AlphaTile.

Provides physical touch emulation via USB HID or BLE HID through an ESP32-S3 stick,
bypassing Android Accessibility / ADB restrictions for hardware-level control.
Maintains duck-type compatibility with DeviceController and HttpDeviceController.
"""

from __future__ import annotations

import logging
import struct
import time
from typing import Any, Iterator
import numpy as np

logger = logging.getLogger(__name__)

# Protocol command constants
CMD_TAP = 0x01
CMD_SWIPE_START = 0x02
CMD_SWIPE_MOVE = 0x03
CMD_SWIPE_END = 0x04
CMD_KEY_BACK = 0x05
CMD_PING = 0x06

COORD_MAX = 10000


def encode_hid_packet(cmd: int, x: int, y: int, extra: int = 0) -> bytes:
    """Encode a 8-byte binary control packet for ESP32-S3 USB/BLE HID stick.

    Packet layout (8 bytes total):
    [0]     cmd (1 byte)
    [1..2]  x coordinate normalized 0..10000 (uint16 big-endian)
    [3..4]  y coordinate normalized 0..10000 (uint16 big-endian)
    [5..6]  extra param / duration ms / pressure (uint16 big-endian)
    [7]     checksum (XOR of bytes 0..6)
    """
    x_clamped = max(0, min(COORD_MAX, x))
    y_clamped = max(0, min(COORD_MAX, y))
    extra_clamped = max(0, min(65535, extra))
    payload = struct.pack(">BHHH", cmd, x_clamped, y_clamped, extra_clamped)
    checksum = 0
    for b in payload:
        checksum ^= b
    return payload + struct.pack("B", checksum)


def decode_hid_packet(data: bytes) -> tuple[int, int, int, int] | None:
    """Validate and decode an 8-byte HID binary packet. Returns (cmd, x, y, extra) or None."""
    if len(data) != 8:
        return None
    checksum = 0
    for b in data[:7]:
        checksum ^= b
    if checksum != data[7]:
        return None
    cmd, x, y, extra = struct.unpack(">BHHH", data[:7])
    return cmd, x, y, extra


class MockSerialPort:
    """Mock serial port interface for testing without hardware."""

    def __init__(self, port: str = "/dev/ttyUSB0", baudrate: int = 115200) -> None:
        self.port = port
        self.baudrate = baudrate
        self.is_open = True
        self.written_bytes = bytearray()

    def write(self, data: bytes) -> int:
        if not self.is_open:
            raise RuntimeError("Serial port closed")
        self.written_bytes.extend(data)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False


class HidDeviceController:
    """Hardware HID controller communicating with ESP32-S3 over USB Serial / BLE Serial.

    Translates tap/swipe commands to 8-byte HID binary packets and delegates screen capture
    to a video frame source (such as HttpDeviceController or Scrcpy).
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        serial_port: Any | None = None,
        port_name: str = "/dev/ttyUSB0",
        baudrate: int = 115200,
        frame_source: Any | None = None,
    ) -> None:
        cfg = config or {}
        screen_cfg = cfg.get("screen", {})
        self.screen_width = int(screen_cfg.get("width", 720))
        self.screen_height = int(screen_cfg.get("height", 1600))
        self.frame_source = frame_source

        if serial_port is not None:
            self._serial = serial_port
        else:
            try:
                import serial
                self._serial = serial.Serial(port_name, baudrate, timeout=1.0)
            except Exception as e:
                logger.warning(
                    "Failed to open hardware serial port %s: %s. Using MockSerialPort.",
                    port_name,
                    e,
                )
                self._serial = MockSerialPort(port_name, baudrate)

    def _normalize_coords(self, x: float, y: float) -> tuple[int, int]:
        """Convert pixel coordinates (0..W, 0..H) to HID normalized space (0..10000)."""
        nx = int(round((float(x) / float(self.screen_width)) * COORD_MAX))
        ny = int(round((float(y) / float(self.screen_height)) * COORD_MAX))
        return max(0, min(COORD_MAX, nx)), max(0, min(COORD_MAX, ny))

    def tap(self, x: int | float, y: int | float) -> None:
        """Send hardware touch tap at (x, y) pixels."""
        nx, ny = self._normalize_coords(x, y)
        pkt = encode_hid_packet(CMD_TAP, nx, ny, extra=50)
        self._serial.write(pkt)
        self._serial.flush()

    def swipe(
        self,
        start_x: int | float,
        start_y: int | float,
        end_x: int | float,
        end_y: int | float,
        duration_ms: int = 120,
        steps: int = 10,
    ) -> None:
        """Send hardware touch swipe trajectory."""
        sx, sy = self._normalize_coords(start_x, start_y)
        ex, ey = self._normalize_coords(end_x, end_y)

        # Start touch down
        self._serial.write(encode_hid_packet(CMD_SWIPE_START, sx, sy, extra=duration_ms))

        # Linear interpolation steps
        safe_steps = max(2, steps)
        for i in range(1, safe_steps):
            t = i / float(safe_steps)
            cx = int(round(sx + (ex - sx) * t))
            cy = int(round(sy + (ey - sy) * t))
            self._serial.write(encode_hid_packet(CMD_SWIPE_MOVE, cx, cy))

        # Touch up at endpoint
        self._serial.write(encode_hid_packet(CMD_SWIPE_END, ex, ey))
        self._serial.flush()

    def press_back(self) -> None:
        """Send hardware Back key press."""
        pkt = encode_hid_packet(CMD_KEY_BACK, 0, 0)
        self._serial.write(pkt)
        self._serial.flush()

    def ping(self) -> bool:
        """Send ping packet to check hardware responsiveness."""
        try:
            pkt = encode_hid_packet(CMD_PING, 0, 0)
            self._serial.write(pkt)
            self._serial.flush()
            return True
        except Exception:
            return False

    def get_screenshot(self) -> np.ndarray | None:
        """Fetch frame from delegate frame_source if configured."""
        if self.frame_source is not None and hasattr(self.frame_source, "get_screenshot"):
            return self.frame_source.get_screenshot()
        return None

    def start_video_stream(self, fps: float = 10.0, backend: str | None = None) -> None:
        if self.frame_source is not None and hasattr(self.frame_source, "start_video_stream"):
            self.frame_source.start_video_stream(fps=fps, backend=backend)

    def iter_video_frames(
        self, fps: float = 10.0, backend: str | None = None
    ) -> Iterator[np.ndarray]:
        if self.frame_source is not None and hasattr(self.frame_source, "iter_video_frames"):
            yield from self.frame_source.iter_video_frames(fps=fps, backend=backend)

    def stop_video_stream(self) -> None:
        if self.frame_source is not None and hasattr(self.frame_source, "stop_video_stream"):
            self.frame_source.stop_video_stream()

    def close(self) -> None:
        if hasattr(self._serial, "close"):
            try:
                self._serial.close()
            except Exception:
                pass
        if self.frame_source is not None and hasattr(self.frame_source, "close"):
            try:
                self.frame_source.close()
            except Exception:
                pass

    def __enter__(self) -> HidDeviceController:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
