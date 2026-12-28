package com.alphatile.bridge

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.media.projection.MediaProjectionManager
import android.os.Bundle
import android.provider.Settings
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import java.net.Inet4Address
import java.net.NetworkInterface
import kotlin.random.Random

/**
 * Minimal control UI: displays LAN IP, port, random 6-digit pairing token,
 * shortcut to Accessibility Settings, and Start/Stop MediaProjection buttons.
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
            text = "1. 开启无障碍服务"
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            }
        }

        val startButton = Button(this).apply {
            text = "2. 开始无线桥接投屏"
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

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 48, 48, 48)
            addView(statusView)
            addView(accButton)
            addView(startButton)
            addView(stopButton)
        }
        setContentView(root)
        refreshStatus("待启动")
    }

    override fun onResume() {
        super.onResume()
        refreshStatus(if (ScreenCaptureService.isRunning) "投屏服务运行中" else "待启动")
    }

    private fun refreshStatus(stateText: String) {
        val ip = detectLocalIpv4()
        val accState = if (GestureAccessibilityService.getInstance() != null) "已开启" else "未开启"
        statusView.text = buildString {
            appendLine("状态：$stateText")
            appendLine("无障碍服务：$accState")
            appendLine("局域网地址：http://$ip:$bridgePort")
            appendLine("配对 Token：$pairingToken")
            appendLine()
            appendLine("PC 端启动命令示例：")
            append("python3 main_bot.py --transport http --phone-ip $ip --http-port $bridgePort --http-token $pairingToken")
        }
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
