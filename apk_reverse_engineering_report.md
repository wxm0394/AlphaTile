# 天天爱消除云游戏 APK 静态逆向分析报告

**目标 APK**：`天天爱消除云游戏_4.7.1.3029701_APKPure.apk`  
**Version**：4.7.1.3029701（versionCode 3029701）  
**分析方式**：apktool 资源/Manifest 解包、JADX Java 反编译、嵌套插件 APK 检查、SO 字符串静态检查  
**状态**：静态初步分析；未运行 APK、未抓取网络流量、未对游戏客户端本体进行动态分析。

> 本报告用于对用户提供的 APK 做互操作性与安全研究。只记录静态证据与可验证推论，不涉及绕过安全检测、伪造支付/请求或规避服务条款的操作步骤。

---

## 1. 关键结论

1. **此文件是腾讯“云游戏容器/启动器”，不是《天天爱消除》完整游戏客户端。** 主 APK Java 层仅反编译出少量 wrapper/loader 类；游戏逻辑并未出现在已提取的主 APK Java 源码中。
2. 主 APK 内有一个压缩插件包，其中包含 `plugin-mc-app-plugin-release-unsigned.apk`（约 9 MB DEX，约 897 个腾讯相关 Java 源文件），其代码主要是云游戏客户端、登录、网络、视频/WebRTC、控制器和设备配置逻辑。它仍不是游戏玩法引擎。
3. APK 使用壳/代理启动流程：`MyWrapperProxyApplication` 从 APK 读取安全资源后加载 native 库；代理应用的目标 Application 是 `com.tencent.gamematrix.mc.host.GmMcHostApplication`。已确认有 native loading 与插件动态加载架构。
4. Manifest 声明了网络、外部存储、安装包请求、悬浮窗、录音、`READ_LOGS` 等权限；其中 `usesCleartextTraffic=true`。这些是能力声明，**不能单凭 Manifest 推断实际使用或漏洞**。
5. SDK 代码中存在应用签名 MD5/SHA-1 读取、假设备 ID 的持久化生成、设备/网络指标采集和安全相关 native 壳。静态搜索没有证实 Java 层存在 root、Frida、Xposed 检测例程；这不代表 native、动态下载插件或服务端没有检测。
6. 未找到天天爱消除棋盘、消除、匹配、掉落、得分等玩法类/算法。云游戏的交互是向远程游戏流发送输入，游戏状态很可能在远程运行环境中，而非此 APK 本地实现。

---

## 2. APK 身份与打包结构

### 主 APK
- 包名：`com.tencent.gamematrix.peng`
- 显示名：`天天爱消除云游戏`
- `versionName=4.7.1.3029701`，`versionCode=3029701`
- `minSdkVersion=17`，`targetSdkVersion=28`
- 架构：主 APK 的 `lib/` 包含 arm64-v8a、armeabi-v7a native 库。
- 关键组件：`McHostHomeActivity` 是启动页；还声明 host 配置、Web 页面、微信/QQ 授权、支付代理页面及 `:plugin` 进程的服务/代理 Activity。

### APK 内嵌的插件包
`assets/plugin-com.tencent.gamematrix.peng-release-1.0.1.zip` 解出：
- `plugin-loader-release.apk`
- `plugin-mc-app-plugin-release-unsigned.apk`
- `plugin-runtime-release.apk`
- `config.json`

该插件配置含插件 APK 名称及 MD5 字符串（loader、microclient、runtime），还列出了 host 可访问 package 白名单。该设计与 Shadow 风格动态插件架构相符。配置里的 MD5 值是包清单/插件装载相关数据；仅凭此处不能断言它就是唯一完整性校验。

插件 APK 自带约 8.9 MB `classes.dex`、约 573 KB `classes2.dex`，以及视频、WebRTC、QUIC、设备/数据采集相关 native 库。JADX 已反编译大部分类，但有少量反编译错误。

---

## 3. 启动与加载链

静态代码显示：
1. Manifest 的 Application 为 `MyWrapperProxyApplication`。
2. `MyWrapperProxyApplication.initProxyApplication()` 获取安装 APK 的 `sourceDir` 并打开 ZipFile。
3. 调用 `Util.PrepareSecurefiles(ctx, apkzf)`，然后 `System.loadLibrary(Util.libname)`。
4. `WrapperProxyApplication` 的 native 方法在 `onCreate()` 调用；Java 字段预设真实 Application 类名为 `com.tencent.gamematrix.mc.host.GmMcHostApplication`。
5. Android 9 (API 28) 上，代理代码尝试通过 `AndroidNClassLoader.inject(...)` 处理类加载。

**解释**：主包有 native 壳/安全资源准备和代理 Application 初始化。JADX 看到的 Java 代码只是启动 stub，真正初始化/插件加载部分还可能落在 native 层或插件模块。不要把这种加载器特征直接等同于恶意行为。

---

## 4. Manifest 权限与组件观察

### 权限
- 网络：`INTERNET`、`ACCESS_NETWORK_STATE`、`ACCESS_WIFI_STATE`、`CHANGE_NETWORK_STATE`
- 存储：`READ_EXTERNAL_STORAGE`、`WRITE_EXTERNAL_STORAGE`、`requestLegacyExternalStorage=true`
- 安装：`REQUEST_INSTALL_PACKAGES`
- 前台/覆盖层：`FOREGROUND_SERVICE`、`SYSTEM_ALERT_WINDOW`
- 音频：`RECORD_AUDIO`、`MODIFY_AUDIO_SETTINGS`
- 日志：`READ_LOGS`

`allowBackup=false`。`usesCleartextTraffic=true` 表示应用策略允许明文 HTTP 流量，但不证明特定业务请求使用 HTTP；应通过运行时流量证据确认。`READ_LOGS` 在现代 Android 上受到系统版本和权限限制，也不等于可读取任意应用日志。

### 组件
主 Activity、插件进程服务、代理 Activity、FileProvider、动态插件 ContentProvider、微信/QQ登录及支付代理组件。部分组件显式 exported，部分由 intent-filter/SDK配置决定。当前报告不尝试利用 exported 组件。

---

## 5. 云游戏插件行为（已确认部分）

插件源码包命名空间包括 `com.tencent.gamematrix.gmcg` 和 `com.tencent.gamematrix.mc`。已查看到：
- 云游戏登录、游戏配置、推荐游戏、游戏分配/启动流程模型与服务类；
- 云游戏播放/网络检测器 `CGPlayDetectorImpl`：请求网关 IP、进行网络延迟检测，将探测结果上传/交给业务服务，含 15 秒超时和进度回调；这是**网络质量检测**，不是已证实的反作弊检测；
- WebRTC/视频解码、流连接、虚拟手柄/游戏手柄事件相关代码；
- `CGSystemUtil` 中可取 CPU 核数、总内存、Android 版本、蓝牙连接状态、包名、签名摘要，以及生成并缓存基于 Android ID 的 fake device ID；
- `HMACSHA256`、MD5/SHA-1 工具方法。

这些功能与云游戏设备适配、账号/客户端识别、遥测或安全校验可能相关，但具体数据上传字段和服务端用途尚未通过完整调用链及运行时观察确认。

---

## 6. 安全/反篡改观察与边界

### 有静态证据
- 主 APK 中的代理/壳启动路径以及 `PrepareSecurefiles`；
- 本地加载 native 库；
- 插件配置列出 APK 与 hash 字段；
- SDK 读当前包签名并计算摘要；
- native 库 `libshell-super.2019.so` 字符串包含 libxhook 1.1.12 及 hook 初始化相关日志；
- 多个 native 库包含加密、日志、设备/网络模块符号或字符串。

### 未证实
- 未在可见 Java 源码中发现明确的 root、模拟器、Frida 或 Xposed 检测流程；
- 未证实 `libxhook` 的用途是反调试、兼容性 hook 或其他功能；它是 hook 库，本身不足以证明反作弊；
- 未检查/逆向所有 native 函数，也未分析远程下发的内容；
- 未对云端游戏服务端进行分析；
- 未证明客户端校验会对游戏内自动操作作出处罚。

**结论**：目前只能说应用有包装/插件完整性机制、签名识别、native 装载和 hook 基础设施；无法据此断言有某类特定的游戏反作弊技术。不要把关键词搜索的缺失当成不存在。

---

## 7. 对现有 Python 自动化脚本的影响

当前 Python 项目通过本地设备 ADB 截图，然后由 OpenCV识别云游戏画面并向设备发送触摸。APK 的云游戏插件包含远程视频流和控制器模块，与该工作流在功能上相邻，但本次静态分析没有找到游戏内部 board 状态 API，也没有发现本地棋盘模型。

因此：
- `LogicSolver` 的消除/评分逻辑是项目自行实现的启发式，不是从 APK 反编译证实的游戏算法；
- `VisionEngine` 的 HSV 模板分类是外部图像识别，而非 APK 内部 vision 子系统；
- ADB/UIAutomator2 输入由 Python 程序发出，不是本 APK 暴露的已知 API；
- 目前不能从此云游戏容器源码推出游戏实际棋盘行列、特殊块规则、计分、关卡服务端校验或账号风控规则。需结合画面和授权的动态测试，且结果只能针对观察到的版本与模式。

---

## 8. 可复现的静态分析产物

本工作区中生成的分析目录：
- `extracted_apk/`：apktool 产物，含 Manifest、资源、主包 smali/native 文件；
- `jadx_output/`：主 APK 的 Java-like 反编译输出；
- `extracted_apk/assets/plugin_extracted/`：内嵌插件包解压结果；
- `plugin_jadx/`：microclient 插件 APK 的 Java-like 反编译输出；
- `reverse_engineering_plan.md`：初始工作计划。

JADX 结果是便于阅读的反编译视图，不是原始源码，个别方法/类可能反编译失败或重命名。对关键判断应回看 smali、DEX、资源和 native 实现。

---

## 9. 后续安全研究建议

若需要继续，建议限定在授权测试账号/设备与正常游戏流程：
1. 对嵌套 loader/runtime APK 单独反编译并映射插件装载链；
2. 提取 APK、插件和 native 库的 SHA-256、签名证书指纹，保存基线；
3. 在隔离测试设备上观察应用启动、网络请求域名/TLS、远程插件下载与云端流媒体会话，不尝试伪造鉴权或支付请求；
4. 通过合法屏幕交互验证 UI、输入时延、棋盘规则，不尝试绕过检测或修改线上服务状态；
5. 若目标是脚本兼容性，优先继续完善外部画面识别与正常触摸输入，并遵守游戏服务条款。

---

## 附录：关键文件

- 主 Manifest：`extracted_apk/AndroidManifest.xml`
- 插件配置：`extracted_apk/assets/plugin_extracted/config.json`
- 主启动 wrapper：`jadx_output/sources/com/tencent/gamematrix/peng/MyWrapperProxyApplication.java`
- 代理 Application：`jadx_output/sources/com/wrapper/proxyapplication/WrapperProxyApplication.java`
- 云游戏网络检测器：`plugin_jadx/sources/com/tencent/gamematrix/gmcg/sdk/impl/CGPlayDetectorImpl.java`
- 系统/签名工具：`plugin_jadx/sources/com/tencent/gamematrix/gmcg/base/utils/CGSystemUtil.java`
