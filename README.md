# 天天爱消除全自动 AI 挂机脚本

基于 **Python + UIAutomator2 + 启发式搜索** 的《天天爱消除》全自动 AI 挂机脚本。通过计算机视觉识别棋盘状态，结合 AlphaGo 级启发式矩阵评分算法，实现智能决策与自动化操作。

---

## 🎯 核心特性

| 特性 | 说明 |
|------|------|
| **防误触过滤** | 基于模板匹配置信度阈值 + 棋盘有效格子比例双重校验，有效拒绝识别异常帧 |
| **AlphaGo 级启发式矩阵评分** | 引入特效消除权重（5连/4连/T型/L型）+ 重力瀑布流权重（底部优先），让 AI 学会制造连击 |
| **死循环黑名单机制** | 短期记忆记录无效交换，自动规避陷入同一无效走法的死循环 |
| **人类化操作抖动** | 滑动时长、坐标、等待时间均引入随机抖动，规避风控检测 |
| **模块化架构** | `DeviceController` / `VisionEngine` / `LogicSolver` 三层解耦，便于扩展与维护 |

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                        main_bot.py                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │DeviceController│  │ VisionEngine  │  │  LogicSolver     │   │
│  │  (u2/ADB)     │  │  (OpenCV)     │  │  (Heuristics)    │   │
│  └──────┬────────┘  └──────┬────────┘  └────────┬─────────┘   │
│         │                  │                  │               │
│         ▼                  ▼                  ▼               │
│  截图/滑动/点击      模板匹配/棋盘识别    启发式搜索/最优走法   │
└─────────────────────────────────────────────────────────────┘
```

---

## 📦 环境依赖

| 依赖 | 版本要求 | 说明 |
|------|----------|------|
| **Python** | 3.10+ (推荐 3.11/3.12) | 3.14 尚未正式发布，建议使用稳定版 |
| **Android 设备** | Android 7.0+ | 需开启 USB 调试 |
| **UIAutomator2** | >=3.0.0 | `pip install uiautomator2` |
| **OpenCV** | >=4.8 | `pip install opencv-python` |
| **NumPy** | >=1.24 | 矩阵运算核心依赖 |
| **adbutils** | >=2.8.0 | ADB 封装库 |
| **Scrcpy** | 可选 | 实时投屏/流式截图，需额外配置兼容版本 |

> ⚠️ **注意**：`pyscrcpy` 与 `adbutils>=2.8.0` 存在版本冲突。如需启用 Scrcpy 流式截图，请在独立虚拟环境中安装兼容版本：
> ```bash
> pip install "adbutils<2.0.0,>=1.0.8" "av<11.0.0,>=9.0.0" "loguru<0.8,>=0.7.2" pyscrcpy==1.0.1
> ```

---

## 🚀 快速开始

### 1. 克隆项目并安装依赖

```bash
git clone <your-repo-url>
cd ttaxc
pip install -r requirements.txt
```

### 2. 连接 Android 设备（支持有线 / 纯无线挂机）

#### 选项 A：一键无线连接（免插线挂机）
手机与电脑处于同一 Wi-Fi 时，无需一直插着数据线：
```bash
# 插入 USB 运行一次无线初始化（自动识别手机 IP 并切换至无线 TCP/IP 模式）
python wifi_setup.py

# 听到提示后拔掉 USB 数据线，以后直接运行 main_bot.py 即可无线挂机！
```

#### 选项 B：普通 USB 调试连接
```bash
# 确保设备已通过 ADB 连接
adb devices

# 初始化 UIAutomator2 服务（首次运行需执行）
python -m uiautomator2 init
```

### 3. 准备模板库

将游戏内各类方块的模板图片放入 `templates/` 目录，结构如下：

```
templates/
├── 1/  # 方块类型 1
│   ├── template_1_row7_col2.png
│   └── ...
├── 2/  # 方块类型 2
│   └── ...
└── ...
```

> 💡 可使用 `tool_extract_tiles.py` 从截图中半自动提取模板。

### 4. 配置 `config.json`

```json
{
  "device": {
    "serial": "auto",
    "screencap_method": "u2"
  },
  "templates": {
    "dir": "templates",
    "match_threshold": 0.82
  },
  "timing": {
    "swipe_duration_ms": 120,
    "swipe_duration_jitter_ms": [40, 160],
    "coordinate_jitter_px": 5,
    "post_swipe_wait_sec": [0.7, 1.2]
  },
  "debug": {
    "enabled": true,
    "save_dir": "debug_output"
  }
}
```

### 5. 运行主程序

```bash
python main_bot.py
```

脚本将自动：
1. 截图并识别棋盘矩阵
2. 调用 `LogicSolver` 计算最优交换
3. 通过 `DeviceController` 执行滑动操作
4. 循环直到无合法走法或手动停止

---

## 🧠 启发式评分详解

`LogicSolver` 采用 **全局模拟 + 启发式评分** 策略，对每个合法交换进行虚拟模拟并打分：

| 匹配类型 | 基础分 | 触发特效 |
|----------|--------|----------|
| 5 连（直线） | **+1000** | 彩色炸弹 |
| T 型 / L 型（相交） | **+500** | 炸弹/火箭 |
| 4 连（直线） | **+300** | 火箭/导弹 |
| 普通 3 连 | **+100** | 无 |

**重力瀑布流权重（Bottom-heavy Weight）**：
```
score += row_index * 10  # 行号越大（越靠近底部），加分越高
```
> 诱导 AI 优先消除底部方块，最大化物理掉落引发的连击概率。

**决策流程**：
1. 遍历所有相邻交换（横向 + 纵向）
2. 过滤 `banned_moves` 黑名单
3. 虚拟交换 → `_find_matches()` 全盘扫描 → `_calculate_total_score()`
4. 选取 **Score 最高** 的走法，Score == 0 视为非法走法

---

## 📁 项目结构

```
ttaxc/
├── main_bot.py           # 主循环入口
├── logic_solver.py       # 核心 AI：启发式搜索与评分
├── vision_engine.py      # 视觉引擎：模板匹配/棋盘识别
├── device_controller.py  # 设备控制：截图/滑动/点击
├── config.json           # 统一配置文件
├── requirements.txt      # Python 依赖
├── templates/            # 方块模板库
├── debug_output/         # 调试截图输出
├── test_phase*.py        # 单元测试
├── auto_setup.py         # 自动化环境配置
└── tool_extract_tiles.py # 模板提取工具
```

---

## 🧪 测试与调试

```bash
# 运行逻辑求解器单元测试
python test_phase3.py

# 运行视觉引擎测试
python test_phase1.py
python test_phase2.py

# 启用调试模式（config.json 中 "debug.enabled": true）
# 将在 debug_output/ 保存每帧识别结果与决策可视化
```

---

## ⚠️ 免责声明

> **本项目仅供技术研究与学习交流使用，请勿用于商业用途或破坏游戏平衡。使用本脚本可能违反游戏用户协议，导致账号封禁等风险，后果自负。**

---

## 📄 许可证

MIT License - 详见 [LICENSE](LICENSE) 文件。