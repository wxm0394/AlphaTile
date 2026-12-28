package com.alphatile.bridge

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.util.DisplayMetrics
import android.util.Log
import android.view.WindowManager
import androidx.core.app.NotificationCompat
import java.io.ByteArrayOutputStream
import java.util.concurrent.atomic.AtomicReference

/**
 * Foreground MediaProjection service (Android 10-14+ compliant) that continuously
 * caches the latest JPEG frame, hosts the LAN ControlServer, and pushes high-FPS
 * binary JPEG frames to connected WebSocket clients via FrameStreamServer.
 */
class ScreenCaptureService : Service(), ImageReader.OnImageAvailableListener {

    companion object {
        const val ACTION_START = "com.alphatile.bridge.ACTION_START"
        const val ACTION_STOP = "com.alphatile.bridge.ACTION_STOP"
        const val EXTRA_RESULT_CODE = "resultCode"
        const val EXTRA_RESULT_DATA = "resultData"
        const val EXTRA_PORT = "port"
        const val EXTRA_TOKEN = "token"

        private const val CHANNEL_ID = "alphatile_bridge_capture"
        private const val NOTIFICATION_ID = 1001
        private const val DEFAULT_PORT = 8765
        private const val JPEG_QUALITY = 85
        private const val TAG = "ScreenCaptureService"

        @Volatile
        var isRunning: Boolean = false
            private set
    }

    private val lifecycleLock = Any()
    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null
    private var controlServer: ControlServer? = null
    @Volatile
    private var frameStreamServer: FrameStreamServer? = null

    private val latestJpeg = AtomicReference<ByteArray?>(null)

    @Volatile
    var screenWidth: Int = 720
        private set

    @Volatile
    var screenHeight: Int = 1600
        private set

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopCaptureAndServer()
            stopSelf()
            return START_NOT_STICKY
        }

        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED)
            ?: Activity.RESULT_CANCELED
        val resultData: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent?.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent?.getParcelableExtra(EXTRA_RESULT_DATA)
        }

        if (resultCode != Activity.RESULT_OK || resultData == null) {
            stopSelf()
            return START_NOT_STICKY
        }

        val port = intent?.getIntExtra(EXTRA_PORT, DEFAULT_PORT) ?: DEFAULT_PORT
        val token = intent?.getStringExtra(EXTRA_TOKEN).orEmpty()
        if (token.isBlank()) {
            Log.e(TAG, "Refusing to start bridge without a non-blank pairing token")
            stopSelf()
            return START_NOT_STICKY
        }

        // Android 10-14+ mandatory: enter foreground with mediaProjection type BEFORE getMediaProjection().
        ensureNotificationChannel()
        val notification = buildNotification(port)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }

        stopCaptureAndServer()

        try {
            synchronized(lifecycleLock) {
                val thread = HandlerThread("AlphaTileCapture").apply { start() }
                val handler = Handler(thread.looper)
                captureThread = thread
                captureHandler = handler

                val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
                val mp = mpm.getMediaProjection(resultCode, resultData)
                    ?: throw IllegalStateException("MediaProjectionManager returned null")

                // Android 14+ mandatory: register callback BEFORE createVirtualDisplay().
                mp.registerCallback(
                    object : MediaProjection.Callback() {
                        override fun onStop() {
                            stopCaptureAndServer()
                            stopSelf()
                        }
                    },
                    handler
                )

                mediaProjection = mp
                startVirtualDisplay(mp, handler)

                val server = ControlServer(
                    port = port,
                    expectedToken = token,
                    captureService = this
                )
                server.start()
                controlServer = server

                val wsServer = FrameStreamServer(
                    port = port + 1,
                    expectedToken = token
                )
                wsServer.start()
                frameStreamServer = wsServer

                isRunning = true
            }
        } catch (exc: Exception) {
            Log.e(TAG, "Failed to start ScreenCaptureService", exc)
            stopCaptureAndServer()
            stopSelf()
            return START_NOT_STICKY
        }

        return START_NOT_STICKY
    }

    private fun startVirtualDisplay(mp: MediaProjection, handler: Handler) {
        val (width, height, densityDpi) = readRealScreenMetrics()
        screenWidth = width
        screenHeight = height

        val reader = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 2)
        reader.setOnImageAvailableListener(this, handler)
        imageReader = reader

        virtualDisplay = mp.createVirtualDisplay(
            "AlphaTileCapture",
            width,
            height,
            densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface,
            null,
            handler
        )
    }

    private fun readRealScreenMetrics(): Triple<Int, Int, Int> {
        val wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val densityDpi = resources.displayMetrics.densityDpi
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bounds = wm.currentWindowMetrics.bounds
            Triple(bounds.width(), bounds.height(), densityDpi)
        } else {
            val metrics = DisplayMetrics()
            @Suppress("DEPRECATION")
            wm.defaultDisplay.getRealMetrics(metrics)
            Triple(metrics.widthPixels, metrics.heightPixels, metrics.densityDpi)
        }
    }

    override fun onImageAvailable(reader: ImageReader) {
        val image = reader.acquireLatestImage() ?: return
        try {
            val bmp = imageToBitmap(image)
            try {
                val out = ByteArrayOutputStream()
                bmp.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out)
                val jpegBytes = out.toByteArray()
                latestJpeg.set(jpegBytes)
                frameStreamServer?.broadcastFrame(jpegBytes)
            } finally {
                bmp.recycle()
            }
        } catch (exc: Exception) {
            Log.w(TAG, "Dropped transient frame", exc)
        } finally {
            image.close()
        }
    }

    private fun imageToBitmap(image: Image): Bitmap {
        val plane = image.planes[0]
        val buffer = plane.buffer
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        val rowPadding = rowStride - pixelStride * image.width

        if (rowPadding == 0) {
            val direct = Bitmap.createBitmap(image.width, image.height, Bitmap.Config.ARGB_8888)
            direct.copyPixelsFromBuffer(buffer)
            return direct
        }

        val padded = Bitmap.createBitmap(
            image.width + rowPadding / pixelStride,
            image.height,
            Bitmap.Config.ARGB_8888
        )
        try {
            padded.copyPixelsFromBuffer(buffer)
            return Bitmap.createBitmap(padded, 0, 0, image.width, image.height)
        } finally {
            padded.recycle()
        }
    }

    fun getLatestScreenshot(): ByteArray? = latestJpeg.get()

    private fun ensureNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val channel = NotificationChannel(
            CHANNEL_ID,
            "AlphaTile Wireless Bridge",
            NotificationManager.IMPORTANCE_LOW
        )
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(port: Int): Notification {
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("AlphaTile Bridge 运行中")
            .setContentText("监听局域网端口 :$port，保持屏幕桥接在线")
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setOngoing(true)
            .build()
    }

    private fun stopCaptureAndServer() {
        val localControl: ControlServer?
        val localWs: FrameStreamServer?
        val localDisplay: VirtualDisplay?
        val localReader: ImageReader?
        val localProjection: MediaProjection?
        val localThread: HandlerThread?

        synchronized(lifecycleLock) {
            isRunning = false
            localControl = controlServer
            controlServer = null
            localWs = frameStreamServer
            frameStreamServer = null
            localDisplay = virtualDisplay
            virtualDisplay = null
            localReader = imageReader
            imageReader = null
            localProjection = mediaProjection
            mediaProjection = null
            localThread = captureThread
            captureThread = null
            captureHandler = null
            latestJpeg.set(null)
        }

        try {
            localControl?.stop()
        } catch (exc: Exception) {
            Log.w(TAG, "Error stopping ControlServer", exc)
        }
        try {
            localWs?.stop()
        } catch (exc: Exception) {
            Log.w(TAG, "Error stopping FrameStreamServer", exc)
        }

        localDisplay?.release()
        localReader?.setOnImageAvailableListener(null, null)
        localReader?.close()
        localProjection?.stop()
        localThread?.quitSafely()
    }

    override fun onDestroy() {
        stopCaptureAndServer()
        super.onDestroy()
    }
}
