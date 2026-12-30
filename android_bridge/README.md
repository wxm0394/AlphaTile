# AlphaTile Android Bridge (`android_bridge`)

A USB-free, ADB-free, root-free LAN wireless control bridge APK (Kotlin, compatible with Android 8.0–14+ / API 26–34).
The APK runs no AI locally—it exposes screenshot capture, synchronous gestures, Back navigation, and the Accessibility UI tree over HTTP while all inference and state-machine logic stays on the PC.

## 1. Build & Install

Open `android_bridge/` in Android Studio, or build with an installed Android SDK:

```bash
cd android_bridge
gradle assembleDebug
```

Install the generated `app/build/outputs/apk/debug/app-debug.apk` on your phone.

## 2. First-Time Phone Authorization

1. Open **AlphaTile Bridge**, tap **"1. Enable Accessibility Service"**, and enable the AlphaTile Wireless Control Bridge service.
2. Return to the app, tap **"2. Start Wireless Bridge Casting"**, and accept the system screen-capture prompt.
3. Note the **LAN IP**, **port (default `8765`)**, and **6-digit pairing token** shown on screen.

## 3. Connect from PC

Override via CLI flags without editing code:

```bash
python3 main_bot.py --transport http --phone-ip 192.168.1.50 --http-port 8765 --http-token 123456
```

Or configure the corresponding fields under `device` in `config.json` (`transport: "http"`).

## 4. API Protocol (Requires `X-AlphaTile-Token` Header)

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Check accessibility service and first-frame readiness |
| `GET` | `/size` | Return physical screen resolution `{"width": ..., "height": ...}` |
| `GET` | `/screenshot` | Return latest cached JPEG (`503` if first frame is not ready) |
| `POST` | `/tap` | Synchronous tap `{"x": 540, "y": 1200}` |
| `POST` | `/swipe` | Synchronous swipe `{"x1": ..., "y1": ..., "x2": ..., "y2": ..., "duration": 120}` |
| `POST` | `/back` | Trigger system Back (`GLOBAL_ACTION_BACK`) |
| `GET` | `/ui_tree` | Return visible accessibility node text, `contentDescription`, and bounding boxes |
