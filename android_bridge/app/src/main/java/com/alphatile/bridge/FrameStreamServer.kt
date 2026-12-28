package com.alphatile.bridge

import android.util.Log
import org.java_websocket.WebSocket
import org.java_websocket.handshake.ClientHandshake
import org.java_websocket.server.WebSocketServer
import java.net.InetSocketAddress
import java.nio.ByteBuffer
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap

/**
 * High-FPS binary WebSocket frame server for pushing raw JPEG screen frames.
 *
 * Runs on (port + 1) e.g., 8766 alongside NanoHTTPD control server. Validates
 * token via connection header `x-alphatile-token` or query parameter `token`.
 */
class FrameStreamServer(
    port: Int,
    private val expectedToken: String
) : WebSocketServer(InetSocketAddress(port)) {

    companion object {
        private const val TAG = "FrameStreamServer"
        private const val MAX_CLIENTS = 4
    }

    init {
        require(expectedToken.isNotBlank()) { "expectedToken must not be blank" }
    }

    private val connectedClients = ConcurrentHashMap.newKeySet<WebSocket>()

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
        if (connectedClients.size >= MAX_CLIENTS) {
            conn.close(4002, "Too many connected clients")
            return
        }

        connectedClients.add(conn)
    }

    override fun onClose(conn: WebSocket?, code: Int, reason: String?, remote: Boolean) {
        if (conn != null) {
            connectedClients.remove(conn)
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
        }
    }

    override fun onStart() {
        // Server started cleanly.
    }

    /**
     * Broadcast latest JPEG bytes to all connected clients.
     */
    fun broadcastFrame(jpegBytes: ByteArray) {
        if (connectedClients.isEmpty()) return
        val buffer = ByteBuffer.wrap(jpegBytes)
        for (client in connectedClients) {
            if (!client.isOpen) {
                connectedClients.remove(client)
                continue
            }
            try {
                client.send(buffer.duplicate())
            } catch (exc: Exception) {
                Log.w(TAG, "Dropping client after send failure", exc)
                connectedClients.remove(client)
            }
        }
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
