package com.alphatile.bridge

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.provider.Settings
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import java.net.Inet4Address
import java.net.NetworkInterface
import kotlin.random.Random

/**
 * Control + permission guide UI:
 *  - Step 1: Accessibility service (required for touch injection & /ui_tree).
 *  - Step 2: Android 13+ Restricted Settings (sideloaded APK must be whitelisted).
 *  - Step 3: Battery optimization whitelist (keep the foreground service alive).
 *  - Step 4: Start MediaProjection bridge.
 */
class MainActivity : AppCompatActivity() {

    private val bridgePort = 8765
    private val pairingToken: String by lazy { Random.nextInt(100000, 999999).toString() }

    private lateinit var statusView: TextView

    private val projectionLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK && result.data != null) {
            val serviceIntent = Intent(this, ScreenCaptureService::class.java).apply {
                action = ScreenCaptureService.ACTION_START
                putExtra(ScreenCaptureService.EXTRA_RESULT_CODE, result.resultCode)
                putExtra(ScreenCaptureService.EXTRA_RESULT_DATA, result.data)
                putExtra(ScreenCaptureService.EXTRA_PORT, bridgePort)
                putExtra(ScreenCaptureService.EXTRA_TOKEN, pairingToken)
            }
            ContextCompat.startForegroundService(this, serviceIntent)
            refreshStatus("投屏服务已启动")
        } else {
            refreshStatus("用户取消了投屏授权")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        statusView = TextView(this).apply {
            textSize = 15f
            setPadding(0, 0, 0, 32)
        }

        val accButton = Button(this).apply {
            text = "1. 开启无障碍服务（触控注入 / UI 树）"
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            }
        }

        val restrictedButton = Button(this).apply {
            text = "2. 允许受限设置（Android 13+ 侧载）"
            setOnClickListener {
                openRestrictedSettings()
            }
        }

        val batteryButton = Button(this).apply {
            text = "3. 电池优化白名单（防杀后台）"
            setOnClickListener {
                openBatteryOptimizationSettings()
            }
        }

        val startButton = Button(this).apply {
            text = "4. 开始无线桥接投屏"
            setOnClickListener {
                val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
                projectionLauncher.launch(mpm.createScreenCaptureIntent())
            }
        }

        val stopButton = Button(this).apply {
            text = "停止桥接服务"
            setOnClickListener {
                val stopIntent = Intent(this, ScreenCaptureService::class.java).apply {
                    action = ScreenCaptureService.ACTION_STOP
                }
                startService(stopIntent)
                refreshStatus("桥接服务已停止")
            }
        }

        val guide = TextView(this).apply {
            textSize = 13f
            setPadding(0, 24, 0, 0)
            text = buildString {
                appendLine("使用说明：")
                appendLine("· 步骤 1 必须开启，否则无法注入点击/滑动，也无法读取 UI 树。")
                appendLine("· 步骤 2 仅 Android 13+ 侧载 APK 需要；若已从应用商店安装可跳过。")
                appendLine("· 步骤 3 建议开启，避免系统在锁屏/省电时杀掉投屏服务。")
                appendLine("· 步骤 4 会弹出系统投屏授权，点“立即开始”即可。")
                appendLine()
                appendLine("WebSocket 推流端口：${bridgePort + 1}（二进制 JPEG 帧）")
            }
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 48, 48, 48)
            addView(statusView)
            addView(accButton)
            addView(restrictedButton)
            addView(batteryButton)
            addView(startButton)
            addView(stopButton)
            addView(guide)
        }

        val scroll = ScrollView(this).apply {
            addView(root)
        }
        setContentView(scroll)
        refreshStatus("待启动")
    }

    override fun onResume() {
        super.onResume()
        refreshStatus(if (ScreenCaptureService.isRunning) "投屏服务运行中" else "待启动")
    }

    private fun refreshStatus(stateText: String) {
        val ip = detectLocalIpv4()
        val accState = if (GestureAccessibilityService.getInstance() != null) "已开启" else "未开启"
        val batteryState = if (isIgnoringBatteryOptimizations()) "已白名单" else "未白名单"
        statusView.text = buildString {
            appendLine("状态：$stateText")
            appendLine("无障碍服务：$accState")
            appendLine("电池优化：$batteryState")
            appendLine("局域网地址：http://$ip:$bridgePort")
            appendLine("WebSocket 推流：ws://$ip:${bridgePort + 1}")
            appendLine("配对 Token：$pairingToken")
            appendLine()
            appendLine("PC 端启动命令示例：")
            append("python3 main_bot.py --transport http --phone-ip $ip --http-port $bridgePort --http-token $pairingToken")
        }
    }

    private fun openRestrictedSettings() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            try {
                startActivity(Intent(Settings.ACTION_MANAGE_APP_RESTRICTED_SETTINGS).apply {
                    data = Uri.parse("package:$packageName")
                })
            } catch (_: Exception) {
                // Some OEMs hide this intent; fall back to app details.
                startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
                    data = Uri.parse("package:$packageName")
                })
            }
        } else {
            startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
                data = Uri.parse("package:$packageName")
            })
        }
    }

    private fun openBatteryOptimizationSettings() {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        if (pm.isIgnoringBatteryOptimizations(packageName)) {
            refreshStatus("已在电池优化白名单中")
            return
        }
        try {
            startActivity(Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS).apply {
                data = Uri.parse("package:$packageName")
            })
        } catch (_: Exception) {
            startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
        }
    }

    private fun isIgnoringBatteryOptimizations(): Boolean {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        return pm.isIgnoringBatteryOptimizations(packageName)
    }

    private fun detectLocalIpv4(): String {
        val interfaces = NetworkInterface.getNetworkInterfaces() ?: return "127.0.0.1"
        for (intf in interfaces) {
            if (!intf.isUp || intf.isLoopback) continue
            for (addr in intf.inetAddresses) {
                if (addr is Inet4Address && !addr.isLoopbackAddress) {
                    return addr.hostAddress ?: continue
                }
            }
        }
        return "127.0.0.1"
    }
}
