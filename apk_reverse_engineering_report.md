# Cloud-Game APK Static Reverse Engineering Report

**Target APK**: `天天爱消除云游戏_4.7.1.3029701_APKPure.apk`  
**Version**: `4.7.1.3029701` (`versionCode 3029701`)  
**Methodology**: `apktool` resource/Manifest unpacking, JADX Java decompilation, nested plugin APK inspection, static `.so` string inspection  
**Status**: Preliminary static analysis only; APK was not executed, no network traffic was captured, and no dynamic analysis of the game client was performed.

> This report documents interoperability and security research on a user-supplied APK. It records only static evidence and verifiable inferences, and contains no instructions for bypassing security checks, forging payments/requests, or evading Terms of Service.

---

## 1. Key Findings

1. **This package is a Tencent Cloud Gaming container/launcher, not the standalone Match-3 game client.** The main APK Java layer decompiles to a small set of wrapper/loader classes; no Match-3 gameplay logic appears in the extracted main APK Java sources.
2. The main APK embeds a compressed plugin bundle containing `plugin-mc-app-plugin-release-unsigned.apk` (~9 MB DEX, ~897 Tencent-related Java source files) implementing cloud-gaming client, login, networking, WebRTC/video streaming, controller, and device configuration logic—still not a local gameplay engine.
3. Startup uses a wrapper/proxy chain: `MyWrapperProxyApplication` loads secure assets and native libraries before delegating to `com.tencent.gamematrix.mc.host.GmMcHostApplication`.
4. The Manifest declares network, external storage, package install, overlay, audio recording, and `READ_LOGS` permissions, with `usesCleartextTraffic=true`. These are capability declarations and **do not by themselves prove runtime usage or vulnerabilities**.
5. SDK code reads package signature MD5/SHA-1 digests, persists a generated device ID, collects device/network metrics, and loads native wrapper libraries. Static search did not confirm Java-layer root/Frida/Xposed checks, which does not rule out native, dynamically downloaded plugin, or server-side checks.
6. No Match-3 board, matching, cascade, or scoring classes were found locally; gameplay state likely executes remotely over the cloud stream.

---

## 2. APK Identity & Packaging

### Main APK
- Package: `com.tencent.gamematrix.peng`
- `versionName=4.7.1.3029701`, `versionCode=3029701`, `minSdkVersion=17`, `targetSdkVersion=28`
- Native ABIs: `arm64-v8a`, `armeabi-v7a`
- Key components: `McHostHomeActivity` launcher, host config, WebView, WeChat/QQ OAuth, payment proxy activities, and `:plugin` process services/proxies.

### Embedded Plugin Bundle
`assets/plugin-com.tencent.gamematrix.peng-release-1.0.1.zip` unpacks:
- `plugin-loader-release.apk`, `plugin-mc-app-plugin-release-unsigned.apk`, `plugin-runtime-release.apk`, and `config.json` (listing plugin filenames, MD5 fields, and host package allowlists consistent with Shadow-style dynamic plugin loading).
- The microclient plugin carries ~8.9 MB `classes.dex`, ~573 KB `classes2.dex`, and video/WebRTC/QUIC/telemetry native libraries.

---

## 3. Startup & Loading Chain

1. Manifest Application is `MyWrapperProxyApplication`.
2. `initProxyApplication()` opens the installed APK `sourceDir` as a `ZipFile`.
3. Invokes `Util.PrepareSecurefiles(ctx, apkzf)` followed by `System.loadLibrary(Util.libname)`.
4. `WrapperProxyApplication` native methods run in `onCreate()`, targeting `com.tencent.gamematrix.mc.host.GmMcHostApplication`.
5. On Android 9 (API 28), proxy code attempts classloader injection via `AndroidNClassLoader.inject(...)`.

---

## 4. Manifest Permissions & Components

- **Permissions**: Network (`INTERNET`, `ACCESS_NETWORK_STATE`, `ACCESS_WIFI_STATE`, `CHANGE_NETWORK_STATE`), Storage (`READ/WRITE_EXTERNAL_STORAGE`, `requestLegacyExternalStorage=true`), Install (`REQUEST_INSTALL_PACKAGES`), Overlay/Foreground (`FOREGROUND_SERVICE`, `SYSTEM_ALERT_WINDOW`), Audio (`RECORD_AUDIO`, `MODIFY_AUDIO_SETTINGS`), Logs (`READ_LOGS`).
- `allowBackup=false`; `usesCleartextTraffic=true` permits cleartext HTTP by policy without proving specific endpoints use HTTP.

---

## 5. Confirmed Cloud-Gaming Plugin Behavior

Under `com.tencent.gamematrix.gmcg` and `com.tencent.gamematrix.mc`:
- Cloud-gaming login, catalog, allocation, and session lifecycle models/services.
- `CGPlayDetectorImpl`: queries gateway IPs and measures network latency (15s timeout)—a **network quality probe**, not confirmed anti-cheat.
- WebRTC video decoding, streaming connection, and virtual gamepad input handling.
- `CGSystemUtil`: reads CPU cores, RAM, Android version, Bluetooth state, package name, signature digest, and generates/caches a derived device ID; utility classes include `HMACSHA256`, MD5, and SHA-1.

---

## 6. Security & Integrity Observations vs. Boundaries

- **Static evidence**: proxy startup + `PrepareSecurefiles`, native library loading, plugin config hash entries, package signature digest reads, and `libshell-super.2019.so` strings referencing `libxhook 1.1.12`.
- **Unconfirmed**: no explicit Java-layer root/emulator/Frida/Xposed routines observed; `libxhook` purpose (compatibility vs. protection) unconfirmed; native functions, remote plugins, and server-side logic were not analyzed.

---

## 7. Implications for the Python Automation Project

Because gameplay runs remotely with no local board API in this APK:
- `LogicSolver` heuristics and `VisionEngine` HSV template matching remain purely external.
- Board dimensions, special-tile rules, scoring, and server-side checks cannot be derived from this cloud-gaming container APK.

---

## 8. Reproducible Static Artifacts & Key Files

- `extracted_apk/` (`AndroidManifest.xml`, `assets/plugin_extracted/config.json`)
- `jadx_output/` (`MyWrapperProxyApplication.java`, `WrapperProxyApplication.java`)
- `plugin_jadx/` (`CGPlayDetectorImpl.java`, `CGSystemUtil.java`)
- `reverse_engineering_plan.md`

---

## 9. Recommended Follow-Up Research (Authorized Scope Only)

1. Decompile nested loader/runtime APKs to map the full plugin loading chain.
2. Record SHA-256 hashes and signing certificate fingerprints for baseline provenance.
3. Observe normal startup, TLS domains, and streaming sessions on an isolated test device without forging auth/payments or evading controls.
