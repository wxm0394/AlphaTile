package com.alphatile.bridge

import android.util.Log
import fi.iki.elonen.NanoHTTPD
import org.json.JSONException
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.security.MessageDigest

/**
 * Lightweight LAN HTTP control bridge exposing screenshot, touch gestures,
 * Back navigation, physical screen size, and Accessibility UI tree.
 */
class ControlServer(
    port: Int,
    private val expectedToken: String,
    private val captureService: ScreenCaptureService
) : NanoHTTPD(port) {

    companion object {
        private const val TAG = "ControlServer"
        private const val MAX_DURATION_MS = 5000L
    }

    init {
        require(expectedToken.isNotBlank()) { "expectedToken must not be blank" }
    }

    override fun serve(session: IHTTPSession): Response {
        val tokenHeader = session.headers["x-alphatile-token"].orEmpty()
        if (!constantTimeEquals(tokenHeader, expectedToken)) {
            return jsonResponse(Response.Status.UNAUTHORIZED, """{"error":"unauthorized"}""")
        }

        return try {
            when (session.uri) {
                "/health" -> handleHealth(session)
                "/size" -> handleSize(session)
                "/screenshot" -> handleScreenshot(session)
                "/tap" -> handleTap(session)
                "/swipe" -> handleSwipe(session)
                "/back" -> handleBack(session)
                "/ui_tree" -> handleUiTree(session)
                else -> jsonResponse(Response.Status.NOT_FOUND, """{"error":"not found"}""")
            }
        } catch (exc: JSONException) {
            jsonResponse(Response.Status.BAD_REQUEST, """{"error":"invalid json body"}""")
        } catch (exc: IllegalArgumentException) {
            jsonResponse(Response.Status.BAD_REQUEST, """{"error":"invalid parameter"}""")
        } catch (exc: Exception) {
            Log.e(TAG, "Unhandled error for ${session.uri}", exc)
            jsonResponse(Response.Status.INTERNAL_ERROR, """{"error":"internal error"}""")
        }
    }

    private fun handleHealth(session: IHTTPSession): Response {
        if (session.method != Method.GET) return methodNotAllowed()
        val accReady = GestureAccessibilityService.getInstance() != null
        val frameReady = captureService.getLatestScreenshot() != null
        val body = JSONObject().apply {
            put("status", "ok")
            put("accessibilityReady", accReady)
            put("frameReady", frameReady)
        }.toString()
        return jsonResponse(Response.Status.OK, body)
    }

    private fun handleSize(session: IHTTPSession): Response {
        if (session.method != Method.GET) return methodNotAllowed()
        val body = JSONObject().apply {
            put("width", captureService.screenWidth)
            put("height", captureService.screenHeight)
        }.toString()
        return jsonResponse(Response.Status.OK, body)
    }

    private fun handleScreenshot(session: IHTTPSession): Response {
        if (session.method != Method.GET) return methodNotAllowed()
        val jpeg = captureService.getLatestScreenshot()
            ?: return newFixedLengthResponse(
                Response.Status.SERVICE_UNAVAILABLE,
                "text/plain",
                "not ready"
            )
        return newFixedLengthResponse(
            Response.Status.OK,
            "image/jpeg",
            ByteArrayInputStream(jpeg),
            jpeg.size.toLong()
        )
    }

    private fun handleTap(session: IHTTPSession): Response {
        if (session.method != Method.POST) return methodNotAllowed()
        val gesture = GestureAccessibilityService.getInstance()
            ?: return jsonResponse(
                Response.Status.SERVICE_UNAVAILABLE,
                """{"error":"accessibility service not enabled"}"""
            )
        val body = readJsonBody(session)
        val x = requireFiniteFloat(body, "x")
        val y = requireFiniteFloat(body, "y")
        val duration = requireDuration(body, 50L)
        val ok = gesture.tapSync(x, y, duration)
        return jsonResponse(Response.Status.OK, """{"status":"ok","handled":$ok}""")
    }

    private fun handleSwipe(session: IHTTPSession): Response {
        if (session.method != Method.POST) return methodNotAllowed()
        val gesture = GestureAccessibilityService.getInstance()
            ?: return jsonResponse(
                Response.Status.SERVICE_UNAVAILABLE,
                """{"error":"accessibility service not enabled"}"""
            )
        val body = readJsonBody(session)
        val x1 = requireFiniteFloat(body, "x1")
        val y1 = requireFiniteFloat(body, "y1")
        val x2 = requireFiniteFloat(body, "x2")
        val y2 = requireFiniteFloat(body, "y2")
        val duration = requireDuration(body, 120L)
        val ok = gesture.swipeSync(x1, y1, x2, y2, duration)
        return jsonResponse(Response.Status.OK, """{"status":"ok","handled":$ok}""")
    }

    private fun handleBack(session: IHTTPSession): Response {
        if (session.method != Method.POST) return methodNotAllowed()
        val gesture = GestureAccessibilityService.getInstance()
            ?: return jsonResponse(
                Response.Status.SERVICE_UNAVAILABLE,
                """{"error":"accessibility service not enabled"}"""
            )
        val ok = gesture.pressBack()
        return jsonResponse(Response.Status.OK, """{"status":"ok","handled":$ok}""")
    }

    private fun handleUiTree(session: IHTTPSession): Response {
        if (session.method != Method.GET) return methodNotAllowed()
        val gesture = GestureAccessibilityService.getInstance()
            ?: return jsonResponse(
                Response.Status.SERVICE_UNAVAILABLE,
                """{"error":"accessibility service not enabled"}"""
            )
        return jsonResponse(Response.Status.OK, gesture.dumpUiTree())
    }

    private fun readJsonBody(session: IHTTPSession): JSONObject {
        val files = HashMap<String, String>()
        session.parseBody(files)
        val raw = files["postData"] ?: "{}"
        return JSONObject(raw)
    }

    private fun requireFiniteFloat(body: JSONObject, key: String): Float {
        val value = body.getDouble(key).toFloat()
        require(value.isFinite() && value >= 0f) { "$key must be finite and non-negative" }
        return value
    }

    private fun requireDuration(body: JSONObject, defaultMs: Long): Long {
        val duration = body.optLong("duration", defaultMs)
        require(duration in 1L..MAX_DURATION_MS) {
            "duration must be in 1..$MAX_DURATION_MS"
        }
        return duration
    }

    private fun constantTimeEquals(a: String, b: String): Boolean =
        MessageDigest.isEqual(
            a.toByteArray(Charsets.UTF_8),
            b.toByteArray(Charsets.UTF_8)
        )

    private fun methodNotAllowed(): Response =
        jsonResponse(Response.Status.METHOD_NOT_ALLOWED, """{"error":"method not allowed"}""")

    private fun jsonResponse(status: Response.Status, body: String): Response =
        newFixedLengthResponse(status, "application/json", body)
}
