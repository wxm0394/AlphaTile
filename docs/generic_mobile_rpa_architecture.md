# 通用移动端 RPA (Robotic Process Automation) 架构设计方案

## 1. 架构目标与定位转变

将原本针对单一消消乐游戏的自动化框架升级为 **通用移动端 RPA 平台**，服务于自动化测试、应用群控、自动化数据采集、电商操作与通用流程自动化。

架构核心原则：
1. **脱离对 ADB / 物理 USB 线的强依赖**：全面支持无障碍服务 APK 通信模式与 ESP32-S3 硬件触控外设模式。
2. **统一设备控制接口抽象**：底层传输通道（ADB / HTTP Bridge / ESP32 HID）对上层业务逻辑完全透明。
3. **四级感知决策引擎 (L0~L3 Perception Pipeline)**：结合无障碍 UI 树、计算机视觉模板匹配、OCR 文本识别与多模态 VLM 大模型。
4. **企业级安全防误触熔断 (Safety Guardrails)**：防止自动化脚本误触发任何形式的真实支付、充值或删除操作。

---

## 2. 总体架构图 (System Architecture)

```
+-----------------------------------------------------------------------------------+
|                                  RPA 业务流程层                                   |
|   (工作流编排引擎 Workflow Engine / 自动化测试脚本 / 数据采集器 / 游戏运行器)      |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                             分层感知与决策层 (Perception Engine)                  |
|  +------------------+  +-------------------+  +------------------+  +-----------+ |
|  | L0: UI Tree      |  | L1: CV Template   |  | L2: OCR Text     |  | L3: VLM   | |
|  | (Accessibility)  |  | (OpenCV / Mat)    |  | (RapidOCR)       |  | (Qwen-VL) | |
|  +------------------+  +-------------------+  +------------------+  +-----------+ |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                        企业级安全护栏 (Enterprise Safety Guard)                    |
|  - 敏感词汇熔断拦截 (支付/充值/购买/提现/注销)                                    |
|  - 关键界面类型拦截 (purchase_prompt, store_checkout)                            |
|  - 坐标安全区域 Clamp 校验与频率防碰撞限制                                       |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                          设备抽象层 (Device Controller Protocol)                   |
|  +--------------------------+  +------------------------+  +--------------------+ |
|  | DeviceController (ADB)   |  | HttpDeviceController   |  | HidDeviceController| |
|  | (pyscrcpy / ADB shell)   |  | (APK WS Push + HTTP)   |  | (ESP32-S3 Serial)  | |
|  +--------------------------+  +------------------------+  +--------------------+ |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                                 物理设备/ Android 端                              |
|  - ADB 调试模式           - android_bridge.apk (WS/HTTP)  - ESP32-S3 HID 触控棒  |
+-----------------------------------------------------------------------------------+
```

---

## 3. 设备传输通道抽象规范

所有控制器统一继承或符合 `DeviceControllerProtocol` 接口规范：

```python
class DeviceControllerProtocol(Protocol):
    def tap(self, x: int | float, y: int | float) -> None: ...
    def swipe(self, start_x: float, start_y: float, end_x: float, end_y: float, duration_ms: int = 120) -> None: ...
    def press_back(self) -> None: ...
    def get_screenshot(self) -> np.ndarray | None: ...
    def get_ui_tree(self) -> list[dict[str, Any]]: ...  # 可选支持
    def close(self) -> None: ...
```

各模式对比如下：

| 控制器模式 | 传输介质 | 优点 | 缺点 | 适用场景 |
|---|---|---|---|---|
| `DeviceController` | USB / Wireless ADB | 零耗电、零第三方软件 | 依赖开发者模式与 USB / 配对码 | 研发阶段、调试模拟器 |
| `HttpDeviceController` | 局域网 WiFi (WebSocket/HTTP) | 完全无线、无 USB 线、低延迟推流 | 需侧载 APK、需无障碍权限 | 通用移动端 RPA 商业侧载 |
| `HidDeviceController` | ESP32-S3 UART / BLE HID | 100% 绕过防作弊与系统限制、无风险 | 需要增加 20 元硬件外设 | 高安全/防封要求商业项目 |

---

## 4. 四层感知与决策流水线 (L0~L3 Perception Pipeline)

1. **L0 Fast-Path (无障碍节点树 `ui_tree`)**：
   - 当控制器支持 `get_ui_tree()` 时优先调用（耗时 < 5ms）。
   - 解析 View 树节点的 `text` / `content-description` / `bounds` 矩形。
   - 可直接命中按钮中心触发点击，跳过视网膜级别的图像算法耗时。

2. **L1 CV 模板与特征匹配 (Template Matching)**：
   - 用于固定的图标、按钮、游戏元素检测。
   - 基于 OpenCV `matchTemplate` 与多尺度缩放（Multiscale Match）。

3. **L2 OCR 文本定位 (OCR Navigation)**：
   - 用于未在 UI 树暴露出文字信息的文字按钮定位。
   - 集成轻量化 RapidOCR / PaddleOCR，实现端到端文本坐标提取。

4. **L3 VLM 多模态大模型兜底 (VLM Fallback)**：
   - 面对复杂的非规则活动弹窗、未知格式验证码、动态引导界面。
   - 输入当前截图与 Context Prompt，由本地部署的 Qwen2-VL-2B 或云端 API 返回操作推荐与归一化点击坐标。

---

## 5. 企业级安全护栏 (Safety Guardrails)

无论上层 RPA 脚本发起了何种操作指令，必须先经过 [`SafetyGuard`](safety_guard.py:55) 的静态与动态双重校验：

```python
class SafetyGuard:
    BLOCKED_KEYWORDS = ("支付", "购买", "充值", "付款", "￥", "¥", "钻石", "提现")

    def validate_action(self, action: UiAction) -> UiAction:
        # 1. 拦截敏感文字描述
        if self.contains_blocked_text(action.label):
            return UiAction(action="back", reason="Blocked sensitive keyword")

        # 2. 拦截敏感界面类型
        if action.screen_type in ("payment", "purchase_prompt"):
            return UiAction(action="back", reason="Blocked payment screen")

        return action
```

---

## 6. 云端集群与多设备管理设计 (Cluster Manager)

用于规模化商业部署：

1. **设备注册与心跳检测 (`/health`)**：
   - APK 定时向云端中心服务发送心跳包（含电池电量、前台应用包名、抓屏 FPS、屏幕分辨率）。
2. **WebSocket 批量推流与指令下发**：
   - 控制中心统一维护 N 台设备的 WebSocket 长连接。
   - 支持单控、组控、批量脚本并发执行。
3. **会话令牌与传输加密**：
   - 所有 HTTP / WebSocket 请求必须携带应用首次启动生成的 `x-alphatile-token`。
