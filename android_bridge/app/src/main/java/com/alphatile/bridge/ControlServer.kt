package com.alphatile.bridge

import fi.iki.elonen.NanoHTTPD
import org.json.JSONObject
import java.io.ByteArrayInputStream

/**
 * Lightweight LAN HTTP control bridge exposing screenshot, touch gestures,
 * Back navigation, physical screen size, and Accessibility UI tree.
 */
class ControlServer(
    port: Int,
    private val expectedToken: String,
    private val captureService: ScreenCaptureService
) : NanoHTTPD(port) {

    override fun serve(session: IHTTPSession): Response {
        if (expectedToken.isNotEmpty()) {
            val tokenHeader = session.headers["x-alphatile-token"].orEmpty()
            if (tokenHeader != expectedToken) {
                return jsonResponse(Response.Status.UNAUTHORIZED, """{"error":"unauthorized"}""")
            }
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
        } catch (exc: Exception) {
            val msg = JSONObject.quote(exc.message ?: "internal error")
            jsonResponse(Response.Status.INTERNAL_ERROR, """{"error":$msg}""")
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
        val x = body.getDouble("x").toFloat()
        val y = body.getDouble("y").toFloat()
        val duration = body.optLong("duration", 50L)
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
        val x1 = body.getDouble("x1").toFloat()
        val y1 = body.getDouble("y1").toFloat()
        val x2 = body.getDouble("x2").toFloat()
        val y2 = body.getDouble("y2").toFloat()
        val duration = body.optLong("duration", 120L)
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
            ?: return jsonResponse(Response.Status.OK, "[]")
        return jsonResponse(Response.Status.OK, gesture.dumpUiTree())
    }

    private fun readJsonBody(session: IHTTPSession): JSONObject {
        val files = HashMap<String, String>()
        session.parseBody(files)
        val raw = files["postData"] ?: "{}"
        return JSONObject(raw)
    }

    private fun methodNotAllowed(): Response =
        jsonResponse(Response.Status.METHOD_NOT_ALLOWED, """{"error":"method not allowed"}""")

    private fun jsonResponse(status: Response.Status, body: String): Response =
        newFixedLengthResponse(status, "application/json", body)
}
