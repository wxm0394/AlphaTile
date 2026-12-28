package com.alphatile.bridge

import android.util.Log
import org.java_websocket.WebSocket
import org.java_websocket.handshake.ClientHandshake
import org.java_websocket.server.WebSocketServer
import java.net.InetSocketAddress
import java.nio.ByteBuffer
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Semaphore
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * High-FPS binary WebSocket frame server for pushing raw JPEG screen frames.
 *
 * Runs on (port + 1) e.g., 8766 alongside NanoHTTPD control server. Validates
 * token via connection header `x-alphatile-token` or query parameter `token`.
 *
 * Performance model:
 *  - A single-slot mailbox ([pendingFrame]) keeps only the latest frame, so a
 *    slow producer never queues stale frames.
 *  - A dedicated daemon sender thread ([FrameStreamSender]) drains the mailbox
 *    and broadcasts to clients, decoupling capture from network I/O.
 *  - Two-level backpressure drops frames for slow clients and disconnects
 *    clients that cannot keep up for [MAX_CONSECUTIVE_DROPS] consecutive frames.
 */
class FrameStreamServer(
    port: Int,
    private val expectedToken: String
) : WebSocketServer(InetSocketAddress(port)) {

    companion object {
        private const val TAG = "FrameStreamServer"
        private const val MAX_CLIENTS = 4

        /** Consecutive dropped frames before a slow client is disconnected (~3s at 10 FPS). */
        private const val MAX_CONSECUTIVE_DROPS = 30
    }

    init {
        require(expectedToken.isNotBlank()) { "expectedToken must not be blank" }
    }

    private val connectedClients = ConcurrentHashMap.newKeySet<WebSocket>()
    private val clientLock = Any()

    // ---- Single-slot latest-frame mailbox ----
    private val pendingFrame = AtomicReference<ByteArray?>(null)
    private val frameSignal = Semaphore(0)
    private val senderRunning = AtomicBoolean(false)
    private var senderThread: Thread? = null
    private val consecutiveDrops = ConcurrentHashMap<WebSocket, Int>()

    override fun onOpen(conn: WebSocket?, handshake: ClientHandshake?) {
        if (conn == null) return

        val tokenHeader = handshake?.getFieldValue("x-alphatile-token").orEmpty()
        val descriptor = handshake?.resourceDescriptor.orEmpty()
        val queryToken = extractQueryParam(descriptor, "token")

        if (!constantTimeEquals(tokenHeader, expectedToken) &&
            !constantTimeEquals(queryToken, expectedToken)
        ) {
            conn.close(4001, "Unauthorized: Token mismatch")
            return
        }

        // Check-then-add must be atomic to avoid exceeding MAX_CLIENTS under concurrency.
        synchronized(clientLock) {
            if (connectedClients.size >= MAX_CLIENTS) {
                conn.close(4002, "Too many connected clients")
                return
            }
            connectedClients.add(conn)
        }
    }

    override fun onClose(conn: WebSocket?, code: Int, reason: String?, remote: Boolean) {
        if (conn != null) {
            connectedClients.remove(conn)
            consecutiveDrops.remove(conn)
        }
    }

    override fun onMessage(conn: WebSocket?, message: String?) {
        // Ping/pong or client control messages can be handled here if needed.
    }

    override fun onMessage(conn: WebSocket?, message: ByteBuffer?) {
        // Binary messages ignored.
    }

    override fun onError(conn: WebSocket?, ex: Exception?) {
        Log.w(TAG, "WebSocket error (conn=${conn?.remoteSocketAddress})", ex)
        if (conn != null) {
            connectedClients.remove(conn)
            consecutiveDrops.remove(conn)
        }
    }

    override fun onStart() {
        // Start the dedicated daemon sender thread.
        senderRunning.set(true)
        val thread = Thread(::senderLoop, "FrameStreamSender").apply {
            isDaemon = true
        }
        senderThread = thread
        thread.start()
    }

    /**
     * Broadcast latest JPEG bytes to all connected clients.
     *
     * Kept for backward compatibility with ScreenCaptureService; delegates to
     * [offerFrame].
     */
    fun broadcastFrame(jpegBytes: ByteArray) {
        offerFrame(jpegBytes)
    }

    /**
     * Offer the latest frame to the single-slot mailbox. If a frame is already
     * pending, it is overwritten (only the newest frame is ever sent).
     */
    fun offerFrame(jpegBytes: ByteArray) {
        if (connectedClients.isEmpty()) return
        pendingFrame.set(jpegBytes)
        if (frameSignal.availablePermits() == 0) {
            frameSignal.release()
        }
    }

    private fun senderLoop() {
        while (senderRunning.get()) {
            try {
                frameSignal.acquire()
            } catch (exc: InterruptedException) {
                // Interrupted during shutdown; exit the loop.
                if (!senderRunning.get()) break
                continue
            }
            val frame = pendingFrame.getAndSet(null) ?: continue
            broadcastToClients(frame)
        }
    }

    private fun broadcastToClients(frame: ByteArray) {
        val buffer = ByteBuffer.wrap(frame)
        for (client in connectedClients) {
            if (!client.isOpen) {
                connectedClients.remove(client)
                consecutiveDrops.remove(client)
                continue
            }

            if (client.hasBufferedData()) {
                // Slow client: drop this frame and count the consecutive drop.
                val drops = (consecutiveDrops[client] ?: 0) + 1
                if (drops >= MAX_CONSECUTIVE_DROPS) {
                    Log.w(TAG, "Client too slow, disconnecting: ${client.remoteSocketAddress}")
                    try {
                        client.close(4003, "Client too slow")
                    } catch (exc: Exception) {
                        Log.w(TAG, "Error closing slow client", exc)
                    }
                    connectedClients.remove(client)
                    consecutiveDrops.remove(client)
                } else {
                    consecutiveDrops[client] = drops
                }
                continue
            }

            try {
                client.send(buffer.duplicate())
                consecutiveDrops[client] = 0
            } catch (exc: Exception) {
                Log.w(TAG, "Dropping client after send failure", exc)
                connectedClients.remove(client)
                consecutiveDrops.remove(client)
            }
        }
    }

    override fun stop() {
        shutdownSender()
        super.stop()
    }

    override fun stop(timeout: Int) {
        shutdownSender()
        super.stop(timeout)
    }

    private fun shutdownSender() {
        senderRunning.set(false)
        senderThread?.interrupt()
        pendingFrame.set(null)
        consecutiveDrops.clear()
    }

    private fun constantTimeEquals(a: String, b: String): Boolean =
        MessageDigest.isEqual(
            a.toByteArray(Charsets.UTF_8),
            b.toByteArray(Charsets.UTF_8)
        )

    private fun extractQueryParam(descriptor: String, paramName: String): String {
        val qIdx = descriptor.indexOf('?')
        if (qIdx < 0) return ""
        val query = descriptor.substring(qIdx + 1)
        for (pair in query.split('&')) {
            val parts = pair.split('=', limit = 2)
            if (parts.size == 2 && parts[0] == paramName) {
                return parts[1]
            }
        }
        return ""
    }
}
