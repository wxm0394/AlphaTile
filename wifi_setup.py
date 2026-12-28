#!/usr/bin/env python3
"""Wireless ADB Auto-Setup and Connection Utility.

Eliminates the need for continuous USB cable connection.
Supports:
1. One-click conversion from USB ADB to Wireless TCP/IP mode (port 5555).
2. Auto-discovery of Android device IP address.
3. Connecting directly to device IP wirelessly.
4. Auto-saving configured device IP to config.json.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from adbutils import AdbClient, AdbError


def load_config(config_path: str | Path = "config.json") -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_config(config: dict[str, Any], config_path: str | Path = "config.json") -> None:
    path = Path(config_path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def get_device_ip(serial: str = "") -> str | None:
    """Extract device local IP address from wlan0 interface."""
    cmd = ["adb"]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(["shell", "ip", "route"])
    
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        # Look for src IP in wlan0 route line
        match = re.search(r"dev\s+wlan0\s+proto\s+\w+\s+scope\s+\w+\s+src\s+(\d+\.\d+\.\d+\.\d+)", res.stdout)
        if match:
            return match.group(1)
        
        # Fallback to ip addr show wlan0
        cmd_alt = ["adb"]
        if serial:
            cmd_alt.extend(["-s", serial])
        cmd_alt.extend(["shell", "ip", "addr", "show", "wlan0"])
        res_alt = subprocess.run(cmd_alt, capture_output=True, text=True, check=True)
        match_alt = re.search(r"inet\s+(\d+\.\d+\.\d+\.\d+)", res_alt.stdout)
        if match_alt:
            return match_alt.group(1)
    except Exception as err:
        print(f"[Wireless setup] Warning: Failed to query IP via shell: {err}")
    return None


def setup_wireless(port: int = 5555) -> bool:
    """Switch USB connected device to wireless TCP/IP mode."""
    client = AdbClient(host="127.0.0.1", port=5037)
    try:
        devices = client.device_list()
    except AdbError as err:
        print(f"[Wireless setup] ADB Error: {err}")
        return False

    if not devices:
        print("[Wireless setup] No online Android device found!")
        print("Please plug in USB once or ensure wireless debugging IP is known.")
        return False

    # Pick the USB device if any
    target_dev = None
    for dev in devices:
        if not dev.serial.startswith("192.168.") and not ":" in dev.serial:
            target_dev = dev
            break
    
    if target_dev is None:
        target_dev = devices[0]
        if target_dev.serial.startswith("192.168.") or ":" in target_dev.serial:
            print(f"[Wireless setup] Already connected wirelessly to {target_dev.serial}")
            return True

    print(f"[Wireless setup] Found target device: {target_dev.serial}")
    
    ip = get_device_ip(target_dev.serial)
    if not ip:
        print("[Wireless setup] Could not automatically detect device Wi-Fi IP address!")
        print("Make sure your phone is connected to the same Wi-Fi network.")
        return False
    
    print(f"[Wireless setup] Device Wi-Fi IP address detected: {ip}")
    
    # Restart adbd in tcpip mode
    print(f"[Wireless setup] Enabling TCP/IP mode on port {port}...")
    subprocess.run(["adb", "-s", target_dev.serial, "tcpip", str(port)], check=True)
    time.sleep(2)
    
    # Connect over Wi-Fi
    target_address = f"{ip}:{port}"
    print(f"[Wireless setup] Connecting to {target_address}...")
    res = subprocess.run(["adb", "connect", target_address], capture_output=True, text=True)
    print(res.stdout.strip())

    if "connected" in res.stdout.lower():
        # Update config.json with wireless serial
        config = load_config()
        if "device" not in config:
            config["device"] = {}
        config["device"]["serial"] = target_address
        save_config(config)
        print(f"[Wireless setup] SUCCESS! Saved serial '{target_address}' to config.json.")
        print("You can now UNPLUG the USB cable and run `python main_bot.py` directly!")
        return True
    else:
        print("[Wireless setup] Failed to connect over Wi-Fi. Check firewall or Wi-Fi network.")
        return False


def connect_saved_device() -> bool:
    """Connect to the device IP specified in config.json."""
    config = load_config()
    serial = config.get("device", {}).get("serial", "")
    if serial and (serial.startswith("192.168.") or ":" in serial):
        print(f"[Wireless setup] Attempting auto-connect to wireless device '{serial}'...")
        res = subprocess.run(["adb", "connect", serial], capture_output=True, text=True)
        print(res.stdout.strip())
        return "connected" in res.stdout.lower() or "already connected" in res.stdout.lower()
    return False


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--connect":
        if not connect_saved_device():
            setup_wireless()
    else:
        setup_wireless()
