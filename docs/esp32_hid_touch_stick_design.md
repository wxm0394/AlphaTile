# ESP32-S3 Bluetooth / USB HID Touch Controller Hardware & Firmware Architecture

## 1. Hardware Role & System Topology

To decouple UI automation from Android Accessibility Service and ADB constraints (no developer mode or PC-to-phone USB cable required), this design uses an **ESP32-S3 external HID touch peripheral**.

```
+----------------+      Serial (CH340/UART)       +-------------------+
|                |  ============================> |                   |
|   PC Host      |    8-Byte Binary HID Protocol  |  ESP32-S3 Stick   |
| (AlphaTile AI) |                                | (Firmware Dual-M) |
+----------------+                                +-------------------+
        ^                                                   ||
        | Frame Push (WebSocket 30fps)                      || USB OTG / BLE HID
        |                                                   \/
+----------------+                                +-------------------+
| Android Device | <----------------------------- | Android Input     |
| (android_bridge|        Physical Touch          | (HID Digitizer /  |
|  / ScreenCap)  |        or HID Events           | Absolute Pointer) |
+----------------+                                +-------------------+
```

---

## 2. Bill of Materials (BOM) & Wiring

| Component | Recommended Spec / Model | Qty | Est. Unit Cost (RMB) | Purpose / Notes |
|---|---|---|---|---|
| MCU Board | ESP32-S3-DevKitC-1 (N8R8) / Mini | 1 | ¥18.00 | Dual-core 240 MHz, native USB OTG |
| USB-UART Bridge | CH340G / CP2102 (onboard) | 1 | Integrated | PC UART command link |
| OTG Adapter/Cable | Type-C Male to Type-A Female / Dual C | 1 | ¥3.50 | Connects to phone native USB port |
| Power | Phone OTG power / external 5V | - | - | Powered by phone or hub in USB OTG mode |

---

## 3. Serial Binary Protocol Specification (PC <-> ESP32-S3)

Communication between PC and ESP32-S3 uses **fixed 8-byte binary packets** for high throughput and sub-millisecond latency (`< 1ms`).

### Packet Layout (8 Bytes)
```
Byte 0      : Command (0x01 TAP, 0x02 SWIPE_START, 0x03 SWIPE_MOVE, 0x04 SWIPE_END, 0x05 KEY_BACK, 0x06 PING)
Byte 1..2   : X coordinate (0..10000 normalized, uint16_be)
Byte 3..4   : Y coordinate (0..10000 normalized, uint16_be)
Byte 5..6   : Extra parameter / press duration ms / pressure (uint16_be)
Byte 7      : Checksum (XOR of Bytes 0..6)
```

---

## 4. ESP32-S3 C++ Firmware Architecture (ESP-IDF / Arduino)

Supports two modes:
- **Mode A: USB HID** (enumerates as an absolute-coordinate USB Digitizer/Touchscreen).
- **Mode B: BLE HID** (enumerates as a BLE absolute-coordinate Touchscreen / mouse).

### USB HID Touchscreen Report Descriptor Snippet (C++)

```cpp
#include "USB.h"
#include "USBHID.h"

// Absolute Digitizer Touchscreen Report Descriptor
static const uint8_t hid_report_descriptor[] = {
    0x05, 0x0D,                    // USAGE_PAGE (Digitizers)
    0x09, 0x04,                    // USAGE (Touch Screen)
    0xA1, 0x01,                    // COLLECTION (Application)
    0x09, 0x22,                    //   USAGE (Finger)
    0xA1, 0x02,                    //   COLLECTION (Logical)
    0x09, 0x42,                    //     USAGE (Tip Switch)
    0x15, 0x00,                    //     LOGICAL_MINIMUM (0)
    0x25, 0x01,                    //     LOGICAL_MAXIMUM (1)
    0x75, 0x01,                    //     REPORT_SIZE (1)
    0x95, 0x01,                    //     REPORT_COUNT (1)
    0x81, 0x02,                    //     INPUT (Data,Var,Abs)
    0x95, 0x07,                    //     REPORT_COUNT (7)
    0x81, 0x03,                    //     INPUT (Cnst,Var,Abs)
    0x05, 0x01,                    //     USAGE_PAGE (Generic Desktop)
    0x09, 0x30,                    //     USAGE (X)
    0x09, 0x31,                    //     USAGE (Y)
    0x15, 0x00,                    //     LOGICAL_MINIMUM (0)
    0x26, 0x10, 0x27,              //     LOGICAL_MAXIMUM (10000)
    0x75, 0x10,                    //     REPORT_SIZE (16)
    0x95, 0x02,                    //     REPORT_COUNT (2)
    0x81, 0x02,                    //     INPUT (Data,Var,Abs)
    0xC0,                          //   END_COLLECTION
    0xC0                           // END_COLLECTION
};
```

---

## 5. PC Software Integration & Python Example

Implemented in `hid_device_controller.py`:

```python
from hid_device_controller import HidDeviceController
from http_device_controller import HttpDeviceController

# Capture frames over WebSocket; send touch via ESP32-S3 HID peripheral
ws_frame_source = HttpDeviceController(config={"device": {"http_host": "192.168.1.100"}})
hid_ctrl = HidDeviceController(
    config={"screen": {"width": 720, "height": 1600}},
    port_name="/dev/ttyUSB0",
    frame_source=ws_frame_source
)

# Physical tap
hid_ctrl.tap(360, 800)

# Trajectory swipe
hid_ctrl.swipe(100, 500, 600, 500, duration_ms=120)
```
