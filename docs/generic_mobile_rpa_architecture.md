# Generic Mobile RPA (Robotic Process Automation) Architecture Design

## 1. Architectural Goals & Positioning

Upgrades the single-game automation framework into a **generic mobile RPA platform** supporting automated QA testing, multi-device orchestration, data collection, e-commerce workflows, and general process automation.

Core design principles:
1. **Decoupled from ADB / USB cables**: Full support for Accessibility-based HTTP bridge APKs and ESP32-S3 HID peripherals.
2. **Unified Device Abstraction**: Upper-layer workflows remain transport-agnostic across ADB, HTTP Bridge, and ESP32 HID.
3. **4-Tier Perception & Decision Pipeline (L0–L3)**: Combines Accessibility UI trees, OpenCV template matching, OCR text localization, and multimodal VLM fallback.
4. **Enterprise Safety Guardrails**: Prevents unintended real-money payments, top-ups, or destructive account actions.

---

## 2. System Architecture

```
+-----------------------------------------------------------------------------------+
|                               RPA Workflow Layer                                  |
|     (Workflow Orchestrator / Automated Test Scripts / Collectors / Game Bots)     |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                         Tiered Perception & Decision Engine                       |
|  +------------------+  +-------------------+  +------------------+  +-----------+ |
|  | L0: UI Tree      |  | L1: CV Template   |  | L2: OCR Text     |  | L3: VLM   | |
|  | (Accessibility)  |  | (OpenCV / Mat)    |  | (RapidOCR)       |  | (Qwen-VL) | |
|  +------------------+  +-------------------+  +------------------+  +-----------+ |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                           Enterprise Safety Guardrails                            |
|  - Sensitive keyword circuit-breaker (pay/buy/top-up/withdraw/delete account)     |
|  - Sensitive screen-type blocking (purchase_prompt, store_checkout)               |
|  - Coordinate safe-zone clamping & rate-limit collision guards                    |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                       Device Abstraction (DeviceControllerProtocol)               |
|  +--------------------------+  +------------------------+  +--------------------+ |
|  | DeviceController (ADB)   |  | HttpDeviceController   |  | HidDeviceController| |
|  | (pyscrcpy / ADB shell)   |  | (APK WS Push + HTTP)   |  | (ESP32-S3 Serial)  | |
|  +--------------------------+  +------------------------+  +--------------------+ |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                             Physical Android Device                               |
|     - ADB Debugging         - android_bridge.apk (WS/HTTP)   - ESP32-S3 HID       |
+-----------------------------------------------------------------------------------+
```

---

## 3. Transport Abstraction Protocol

All controllers conform to `DeviceControllerProtocol`:

```python
class DeviceControllerProtocol(Protocol):
    def tap(self, x: int | float, y: int | float) -> None: ...
    def swipe(self, start_x: float, start_y: float, end_x: float, end_y: float, duration_ms: int = 120) -> None: ...
    def press_back(self) -> None: ...
    def get_screenshot(self) -> np.ndarray | None: ...
    def get_ui_tree(self) -> list[dict[str, Any]]: ...  # Optional
    def close(self) -> None: ...
```

| Controller | Transport | Pros | Cons | Best Fit |
|---|---|---|---|---|
| `DeviceController` | USB / Wireless ADB | Zero extra app overhead | Requires Developer Mode & ADB pairing | Dev & emulator debugging |
| `HttpDeviceController` | LAN Wi-Fi (WS/HTTP) | Fully wireless, low-latency streaming | Requires sideloaded APK & Accessibility permission | General mobile RPA |
| `HidDeviceController` | ESP32-S3 UART / BLE HID | Hardware-level input without ADB/Accessibility touch | Requires ~¥20 external hardware | High-isolation environments |

---

## 4. 4-Tier Perception & Decision Pipeline (L0–L3)

1. **L0 Fast-Path (Accessibility `ui_tree`)**: Invoked first when available (`< 5ms`), parsing `text`, `content-description`, and `bounds` to tap button centers directly without image processing.
2. **L1 CV Template Matching**: Multiscale OpenCV `matchTemplate` for fixed icons, buttons, and game elements.
3. **L2 OCR Localization**: Lightweight RapidOCR / PaddleOCR for text buttons not exposed in the UI tree.
4. **L3 VLM Fallback**: Local Qwen2-VL-2B or cloud VLM API for irregular popups, unfamiliar modals, or dynamic onboarding flows.

---

## 5. Enterprise Safety Guardrails

Every action passes through [`SafetyGuard`](safety_guard.py:55) before execution:

```python
class SafetyGuard:
    BLOCKED_KEYWORDS = ("支付", "购买", "充值", "付款", "￥", "¥", "钻石", "提现")

    def validate_action(self, action: UiAction) -> UiAction:
        # 1. Block sensitive UI labels
        if self.contains_blocked_text(action.label):
            return UiAction(action="back", reason="Blocked sensitive keyword")

        # 2. Block sensitive screen categories
        if action.screen_type in ("payment", "purchase_prompt"):
            return UiAction(action="back", reason="Blocked payment screen")

        return action
```

---

## 6. Cloud Cluster & Multi-Device Management

1. **Device Registration & Heartbeats (`/health`)**: APKs periodically report battery level, foreground package, capture FPS, and screen resolution.
2. **WebSocket Fleet Streaming & Dispatch**: Central controller maintains persistent connections across `N` devices for single, group, or batch execution.
3. **Session Token Auth**: All HTTP/WebSocket calls must present the `x-alphatile-token` generated on first launch.
