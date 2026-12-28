"""Offline unit tests for HidDeviceController and the ESP32-S3 HID binary protocol."""

from __future__ import annotations

import numpy as np
import pytest

from hid_device_controller import (
    CMD_KEY_BACK,
    CMD_PING,
    CMD_SWIPE_END,
    CMD_SWIPE_MOVE,
    CMD_SWIPE_START,
    CMD_TAP,
    COORD_MAX,
    HidDeviceController,
    MockSerialPort,
    decode_hid_packet,
    encode_hid_packet,
)


def test_encode_decode_hid_packet_roundtrip() -> None:
    """A valid 8-byte packet should round-trip through encode/decode."""
    pkt = encode_hid_packet(CMD_TAP, 5000, 2500, extra=50)
    assert len(pkt) == 8
    decoded = decode_hid_packet(pkt)
    assert decoded is not None
    cmd, x, y, extra = decoded
    assert cmd == CMD_TAP
    assert x == 5000
    assert y == 2500
    assert extra == 50


def test_encode_hid_packet_clamps_coordinates() -> None:
    """Out-of-range coordinates should be clamped to 0..COORD_MAX."""
    pkt = encode_hid_packet(CMD_TAP, -100, 99999)
    decoded = decode_hid_packet(pkt)
    assert decoded is not None
    _, x, y, _ = decoded
    assert x == 0
    assert y == COORD_MAX


def test_decode_hid_packet_rejects_corrupt_checksum() -> None:
    """A packet with a bad checksum should be rejected."""
    pkt = bytearray(encode_hid_packet(CMD_TAP, 100, 200))
    pkt[7] ^= 0xFF  # corrupt checksum
    assert decode_hid_packet(bytes(pkt)) is None


def test_decode_hid_packet_rejects_wrong_length() -> None:
    assert decode_hid_packet(b"\x01\x00") is None


def test_hid_controller_tap_writes_encoded_packet() -> None:
    """tap() should write a CMD_TAP packet with normalized coordinates."""
    serial = MockSerialPort()
    ctrl = HidDeviceController(
        config={"screen": {"width": 720, "height": 1600}},
        serial_port=serial,
    )
    ctrl.tap(360, 800)
    assert len(serial.written_bytes) == 8
    decoded = decode_hid_packet(bytes(serial.written_bytes))
    assert decoded is not None
    cmd, x, y, _ = decoded
    assert cmd == CMD_TAP
    # 360/720*10000 = 5000, 800/1600*10000 = 5000
    assert x == 5000
    assert y == 5000


def test_hid_controller_swipe_writes_trajectory() -> None:
    """swipe() should write START, MOVE..., END packets."""
    serial = MockSerialPort()
    ctrl = HidDeviceController(
        config={"screen": {"width": 720, "height": 1600}},
        serial_port=serial,
    )
    ctrl.swipe(0, 0, 720, 1600, duration_ms=120, steps=4)
    assert len(serial.written_bytes) == 8 * (1 + 3 + 1)  # start + 3 moves + end
    cmds = [
        decode_hid_packet(bytes(serial.written_bytes[i : i + 8]))[0]
        for i in range(0, len(serial.written_bytes), 8)
    ]
    assert cmds[0] == CMD_SWIPE_START
    assert cmds[-1] == CMD_SWIPE_END
    assert CMD_SWIPE_MOVE in cmds


def test_hid_controller_press_back_writes_key_packet() -> None:
    serial = MockSerialPort()
    ctrl = HidDeviceController(serial_port=serial)
    ctrl.press_back()
    decoded = decode_hid_packet(bytes(serial.written_bytes))
    assert decoded is not None
    assert decoded[0] == CMD_KEY_BACK


def test_hid_controller_ping_returns_true() -> None:
    serial = MockSerialPort()
    ctrl = HidDeviceController(serial_port=serial)
    assert ctrl.ping() is True
    decoded = decode_hid_packet(bytes(serial.written_bytes))
    assert decoded is not None
    assert decoded[0] == CMD_PING


def test_create_device_controller_returns_hid_for_hid_transport(monkeypatch) -> None:
    """create_device_controller should instantiate HidDeviceController for transport='hid'."""
    from device_controller import create_device_controller

    cfg = {
        "device": {
            "transport": "hid",
            "hid_port": "/dev/ttyUSB0",
            "hid_baudrate": 115200,
        },
        "screen": {"width": 720, "height": 1600},
    }
    ctrl = create_device_controller(cfg)
    assert isinstance(ctrl, HidDeviceController)
    ctrl.close()


def test_config_validates_hid_transport_settings() -> None:
    """normalize_config should accept transport='hid' and carry hid settings."""
    from config_loader import normalize_config

    cfg = normalize_config(
        {
            "device": {
                "transport": "hid",
                "hid_port": "/dev/ttyACM0",
                "hid_baudrate": 921600,
            }
        }
    )
    assert cfg["device"]["transport"] == "hid"
    assert cfg["device"]["hid_port"] == "/dev/ttyACM0"
    assert cfg["device"]["hid_baudrate"] == 921600


def test_config_rejects_invalid_hid_baudrate() -> None:
    from config_loader import normalize_config

    with pytest.raises(ValueError):
        normalize_config({"device": {"transport": "hid", "hid_baudrate": 0}})


def test_hid_controller_delegates_screenshot_to_frame_source() -> None:
    class FakeFrameSource:
        def get_screenshot(self) -> np.ndarray:
            return np.full((8, 8, 3), 7, dtype=np.uint8)

    ctrl = HidDeviceController(serial_port=MockSerialPort(), frame_source=FakeFrameSource())
    frame = ctrl.get_screenshot()
    assert frame is not None
    assert frame.shape == (8, 8, 3)


def test_hid_controller_close_closes_serial() -> None:
    serial = MockSerialPort()
    ctrl = HidDeviceController(serial_port=serial)
    ctrl.close()
    assert serial.is_open is False
