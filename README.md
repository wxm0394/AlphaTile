# AlphaTile — Automated Match-3 AI Bot

An automated Match-3 bot built with **Python + UIAutomator2 + Heuristic Search**. It recognizes the board via computer vision and selects high-value moves using an AlphaGo-inspired heuristic scoring matrix.

---

## Core Features

| Feature | Description |
|------|------|
| **False-Trigger Filtering** | Dual verification via template-matching confidence thresholds and valid-tile ratio rejects anomalous frames |
| **Heuristic Matrix Scoring** | Combines special-tile weights (5-in-a-row / 4-in-a-row / T-shape / L-shape) with bottom-heavy gravity cascade weights to chain combos |
| **Loop Blacklist** | Short-term memory tracks ineffective swaps to prevent infinite retry loops |
| **Humanized Input Jitter** | Randomizes swipe duration, coordinates, and post-move delays |
| **Modular Architecture** | Clean 3-layer separation (`DeviceController` / `VisionEngine` / `LogicSolver`) |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        main_bot.py                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │DeviceController│  │ VisionEngine  │  │  LogicSolver     │   │
│  │  (u2/ADB)     │  │  (OpenCV)     │  │  (Heuristics)    │   │
│  └──────┬────────┘  └──────┬────────┘  └────────┬─────────┘   │
│         │                  │                  │               │
│         ▼                  ▼                  ▼               │
│  Capture/Swipe/Tap   Template Matching   Heuristic Search     │
└─────────────────────────────────────────────────────────────┘
```

---

## Requirements

| Dependency | Version | Notes |
|------|----------|------|
| **Python** | 3.10+ (3.11/3.12 recommended) | Stable release recommended |
| **Android Device** | Android 7.0+ | USB debugging enabled (or use `android_bridge`) |
| **UIAutomator2** | `>=3.0.0` | `pip install uiautomator2` |
| **OpenCV** | `>=4.8` | `pip install opencv-python` |
| **NumPy** | `>=1.24` | Matrix operations |
| **adbutils** | `>=2.8.0` | ADB wrapper |
| **Scrcpy** | Optional | Streaming capture (requires separate compatible venv) |

> **Note**: `pyscrcpy` conflicts with `adbutils>=2.8.0`. If you need Scrcpy streaming, install compatible pins in a separate virtual environment:
> ```bash
> pip install "adbutils<2.0.0,>=1.0.8" "av<11.0.0,>=9.0.0" "loguru<0.8,>=0.7.2" pyscrcpy==1.0.1
> ```

---

## Quick Start

### 1. Clone & Install Dependencies
```bash
git clone <your-repo-url>
cd ttaxc
pip install -r requirements.txt
```

### 2. Connect Android Device (Wired or Wireless)

#### Option A: One-Click Wireless Setup
When phone and PC share the same Wi-Fi:
```bash
# Run once with USB connected to detect phone IP and switch to TCP/IP mode
python wifi_setup.py

# Unplug USB when prompted, then run main_bot.py wirelessly
```

#### Option B: Standard USB Debugging
```bash
adb devices
python -m uiautomator2 init
```

### 3. Prepare Tile Templates
Place tile templates under `templates/`:
```
templates/
├── 1/  # Tile type 1
│   ├── template_1_row7_col2.png
│   └── ...
├── 2/  # Tile type 2
│   └── ...
└── ...
```
> Use `tool_extract_tiles.py` to semi-automatically extract templates from screenshots.

### 4. Configure `config.json`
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

### 5. Run
```bash
python main_bot.py
```

---

## Heuristic Scoring Details

`LogicSolver` simulates every legal swap globally and scores outcomes:

| Match Type | Base Score | Special Tile |
|----------|--------|----------|
| 5-in-a-row (line) | **+1000** | Color bomb |
| T-shape / L-shape | **+500** | Bomb / Rocket |
| 4-in-a-row (line) | **+300** | Rocket / Missile |
| Standard 3-match | **+100** | None |

**Bottom-Heavy Gravity Weight**:
```
score += row_index * 10  # Higher row index (closer to bottom) gets bonus weight
```

---

## Project Structure

```
ttaxc/
├── main_bot.py           # Main loop entry point
├── logic_solver.py       # Heuristic search & scoring AI
├── vision_engine.py      # OpenCV template matching & board recognition
├── device_controller.py  # Screen capture / swipe / tap abstraction
├── config.json           # Unified configuration
├── requirements.txt      # Python dependencies
├── templates/            # Tile template library
├── debug_output/         # Debug frame visualizations
├── test_phase*.py        # Unit tests
├── auto_setup.py         # Automated environment setup
└── tool_extract_tiles.py # Template extraction helper
```

---

## Testing & Debugging

```bash
python test_phase3.py
python test_phase1.py
python test_phase2.py
```

---

## Disclaimer

> **This project is strictly for technical research and educational purposes. Do not use it commercially or to disrupt game balance. Using automation scripts may violate game Terms of Service and risk account suspension.**

---

## License

MIT License — see [LICENSE](LICENSE).
