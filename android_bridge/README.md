# AlphaTile Android Bridge (`android_bridge`)

无 USB、无 ADB、无 Root 的局域网无线控制桥 APK（Kotlin，兼容 Android 8.0–14+ / API 26–34）。
APK 本身不跑 AI，仅暴露截屏、同步手势、返回键与无障碍界面树接口，AI 推理与状态机全部留在 PC 端。

## 1. 构建与安装

在 Android Studio 中直接打开 `android_bridge/` 目录，或使用已安装 Android SDK 的环境执行：

```bash
cd android_bridge
gradle assembleDebug
```

将生成的 `app/build/outputs/apk/debug/app-debug.apk` 安装到手机即可。

## 2. 手机端首次授权

1. 打开 **AlphaTile Bridge**，点击 **「1. 开启无障碍服务」** 并启用「AlphaTile 无线控制桥」。
2. 返回 App，点击 **「2. 开始无线桥接投屏」**，在系统弹窗点击允许。
3. 记下界面显示的 **局域网 IP**、**端口（默认 8765）** 与 **6 位配对 Token**。

## 3. PC 端连接

无需改代码，直接通过命令行参数覆盖即可：

```bash
python3 main_bot.py --transport http --phone-ip 192.168.1.50 --http-port 8765 --http-token 123456
```

或将对应字段写入 `config.json` 的 `device` 节（`transport: "http"`）。

## 4. API 协议（请求头需携带 `X-AlphaTile-Token`）

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 检查无障碍服务与首帧就绪状态 |
| `GET` | `/size` | 返回真实物理分辨率 `{"width": ..., "height": ...}` |
| `GET` | `/screenshot` | 返回最新缓存 JPEG（首帧未就绪返回 `503`） |
| `POST` | `/tap` | 同步点击 `{"x": 540, "y": 1200}` |
| `POST` | `/swipe` | 同步滑动 `{"x1": ..., "y1": ..., "x2": ..., "y2": ..., "duration": 120}` |
| `POST` | `/back` | 触发系统返回键 `GLOBAL_ACTION_BACK` |
| `GET` | `/ui_tree` | 返回可见无障碍节点文本、`contentDescription` 与坐标框 |
