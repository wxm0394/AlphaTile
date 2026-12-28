# ESP32-S3 蓝牙/USB HID 触控棒硬件方案与固件架构设计

## 1. 硬件定位与系统拓扑

为了解决 Android 无障碍服务与 ADB 限制（免开启开发者模式、免物理 USB 连 PC、绕过安全防作弊检测），本方案采用 **ESP32-S3 硬件触控外设**。

```
+----------------+      Serial (CH340/UART)       +-------------------+
|                |  ============================> |                   |
|   PC 控制端    |    8-Byte Binary HID Protocol  |  ESP32-S3 触控棒   |
| (AlphaTile AI) |                                | (Firmware Dual-M) |
+----------------+                                +-------------------+
        ^                                                   ||
        | Frame Push (WebSocket 30fps)                      || USB OTG / BLE HID
        |                                                   \/
+----------------+                                +-------------------+
| Android 实机   | <----------------------------- | Android 触控输入  |
| (android_bridge|        Physical Touch          | (HID Digitizer /  |
|  / ScreenCap)  |        or HID Events           | Absolute Pointer) |
+----------------+                                +-------------------+
```

---

## 2. BOM 清单与硬件接线

| 元器件名称 | 推荐规格 / 型号 | 数量 | 参考单价 (RMB) | 用途与说明 |
|---|---|---|---|---|
| 主控板 | ESP32-S3-DevKitC-1 (N8R8) / Mini | 1 | ¥18.00 | 双核 240MHz, 原生 USB OTG 支持 |
| USB 转串口 | CH340G / CP2102 (开发板集成) | 1 | 集成 | PC 端 UART 指令通信 |
| OTG 转接头/线 | Type-C Male to Type-A Female / Dual C | 1 | ¥3.50 | 连手机 Native USB 接口 |
| 供电模块 | 手机 OTG 反向供电 / 独立 5V | - | - | USB OTG 模式由手机或 HUB 供电 |

---

## 3. 串口二进制通信协议规范 (PC <-> ESP32-S3)

PC 与 ESP32-S3 之间使用 **定长 8 字节二进制数据包** 通信，保证高吞吐量与极低延迟（< 1ms）。

### 数据包结构 (8 Bytes)
```
Byte 0      : Command (0x01 TAP, 0x02 SWIPE_START, 0x03 SWIPE_MOVE, 0x04 SWIPE_END, 0x05 KEY_BACK, 0x06 PING)
Byte 1..2   : X 坐标 (0..10000 归一化, uint16_be)
Byte 3..4   : Y 坐标 (0..10000 归一化, uint16_be)
Byte 5..6   : Extra 参数 / 按压时间 ms / 压力值 (uint16_be)
Byte 7      : Checksum (Byte 0..6 的 XOR 异或校验和)
```

---

## 4. ESP32-S3 C++ 固件架构 (ESP-IDF / Arduino)

固件需支持双模式：
- **模式 A：USB HID 模式**（伪装成 USB Digitizer/Touchscreen 绝对坐标设备）。
- **模式 B：BLE HID 模式**（伪装成 BLE 绝对坐标 Touchscreen / 蓝牙鼠标）。

### USB HID Touchscreen 描述符片段 (C++)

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

## 5. PC 端软件适配与 Python 使用示例

Python 端模块 `hid_device_controller.py` 提供全套实现：

```python
from hid_device_controller import HidDeviceController
from http_device_controller import HttpDeviceController

# 画面从 WebSocket 获取，触控走 ESP32-S3 硬件触控棒
ws_frame_source = HttpDeviceController(config={"device": {"http_host": "192.168.1.100"}})
hid_ctrl = HidDeviceController(
    config={"screen": {"width": 720, "height": 1600}},
    port_name="/dev/ttyUSB0",
    frame_source=ws_frame_source
)

# 执行物理 Tap 触控
hid_ctrl.tap(360, 800)

# 执行轨迹滑动
hid_ctrl.swipe(100, 500, 600, 500, duration_ms=120)
```
