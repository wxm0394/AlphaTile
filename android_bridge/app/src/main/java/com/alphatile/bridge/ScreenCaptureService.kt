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
import android.graphics.Canvas
import android.graphics.PixelFormat
import android.graphics.Rect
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
import android.os.SystemClock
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
 *
 * Performance optimizations:
 *  - Frame-rate throttling to DEFAULT_MAX_FPS (10 FPS) using a monotonic clock.
 *  - Reused Bitmap / Canvas / ByteArrayOutputStream buffers to avoid per-frame
 *    allocations in steady state.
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

        /** Target capture rate. 10 FPS keeps CPU/GC low while remaining responsive. */
        private const val DEFAULT_MAX_FPS = 10
        private const val minFrameIntervalMs = 1000L / DEFAULT_MAX_FPS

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

    // ---- Reused capture buffers (only touched on the captureThread) ----
    private var lastEncodedAtMs: Long = 0L
    private var paddedBitmap: Bitmap? = null
    private var frameBitmap: Bitmap? = null
    private var frameCanvas: Canvas? = null
    private val srcRect = Rect()
    private val dstRect = Rect()
    private val jpegBuffer = ByteArrayOutputStream(256 * 1024)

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
            // Frame-rate throttle: drop frames that arrive faster than the target FPS.
            val now = SystemClock.elapsedRealtime()
            if (now - lastEncodedAtMs < minFrameIntervalMs) {
                return
            }
            lastEncodedAtMs = now

            val bmp = imageToBitmap(image)
            try {
                jpegBuffer.reset()
                bmp.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, jpegBuffer)
                val jpegBytes = jpegBuffer.toByteArray()
                latestJpeg.set(jpegBytes)
                frameStreamServer?.broadcastFrame(jpegBytes)
            } finally {
                // frameBitmap is reused; do not recycle here.
            }
        } catch (exc: Exception) {
            Log.w(TAG, "Dropped transient frame", exc)
        } finally {
            image.close()
        }
    }

    /**
     * Convert an RGBA_8888 Image plane into a reused ARGB_8888 Bitmap.
     *
     * When the plane has row padding, the raw buffer is copied into a reused
     * [paddedBitmap] and then cropped into a reused [frameBitmap] via a reused
     * [frameCanvas]. In steady state this performs zero Bitmap allocations.
     */
    private fun imageToBitmap(image: Image): Bitmap {
        val plane = image.planes[0]
        val buffer = plane.buffer
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        val width = image.width
        val height = image.height
        val rowPadding = rowStride - pixelStride * width

        if (rowPadding == 0) {
            val bmp = ensureFrameBitmap(width, height)
            buffer.rewind()
            bmp.copyPixelsFromBuffer(buffer)
            return bmp
        }

        // Padded width must be at least the actual width; round up to avoid
        // non-divisible rowPadding causing an undersized buffer.
        val paddedWidth = width + (rowPadding + pixelStride - 1) / pixelStride
        val padded = ensurePaddedBitmap(paddedWidth, height)
        buffer.rewind()
        padded.copyPixelsFromBuffer(buffer)

        val frame = ensureFrameBitmap(width, height)
        val canvas = ensureFrameCanvas(frame)
        srcRect.set(0, 0, width, height)
        dstRect.set(0, 0, width, height)
        canvas.drawBitmap(padded, srcRect, dstRect, null)
        return frame
    }

    private fun ensurePaddedBitmap(width: Int, height: Int): Bitmap {
        val current = paddedBitmap
        if (current != null && current.width == width && current.height == height) {
            return current
        }
        current?.recycle()
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
            paddedBitmap = it
        }
    }

    private fun ensureFrameBitmap(width: Int, height: Int): Bitmap {
        val current = frameBitmap
        if (current != null && current.width == width && current.height == height) {
            return current
        }
        current?.recycle()
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
            frameBitmap = it
        }
    }

    private fun ensureFrameCanvas(bitmap: Bitmap): Canvas {
        val current = frameCanvas
        if (current != null) {
            return current
        }
        return Canvas(bitmap).also {
            frameCanvas = it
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

        // Each release step is independently guarded so a failure in one does not
        // skip the remaining cleanup steps.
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
        try {
            localDisplay?.release()
        } catch (exc: Exception) {
            Log.w(TAG, "Error releasing VirtualDisplay", exc)
        }
        try {
            localReader?.setOnImageAvailableListener(null, null)
        } catch (exc: Exception) {
            Log.w(TAG, "Error clearing ImageReader listener", exc)
        }
        try {
            localReader?.close()
        } catch (exc: Exception) {
            Log.w(TAG, "Error closing ImageReader", exc)
        }
        try {
            localProjection?.stop()
        } catch (exc: Exception) {
            Log.w(TAG, "Error stopping MediaProjection", exc)
        }
        try {
            localThread?.quitSafely()
        } catch (exc: Exception) {
            Log.w(TAG, "Error quitting capture thread", exc)
        }

        // After the capture thread is stopped (no more onImageAvailable callbacks),
        // safely recycle the reused bitmaps and drop the canvas.
        try {
            paddedBitmap?.recycle()
            frameBitmap?.recycle()
        } catch (exc: Exception) {
            Log.w(TAG, "Error recycling capture bitmaps", exc)
        }
        paddedBitmap = null
        frameBitmap = null
        frameCanvas = null
        lastEncodedAtMs = 0L
    }

    override fun onDestroy() {
        stopCaptureAndServer()
        super.onDestroy()
    }
}
