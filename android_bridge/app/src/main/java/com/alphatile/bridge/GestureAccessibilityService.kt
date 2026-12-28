package com.alphatile.bridge

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Path
import android.graphics.Rect
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * AccessibilityService providing synchronous touch gestures, system Back action,
 * and fast UI tree extraction for SafetyGuard / popup detection.
 */
class GestureAccessibilityService : AccessibilityService() {

    companion object {
        private val activeInstance = AtomicReference<GestureAccessibilityService?>(null)

        fun getInstance(): GestureAccessibilityService? = activeInstance.get()
    }

    override fun onServiceConnected() {
        super.onServiceConnected()
        activeInstance.set(this)
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // Passive inspection on demand via /ui_tree.
    }

    override fun onInterrupt() {
        // No-op.
    }

    override fun onDestroy() {
        activeInstance.compareAndSet(this, null)
        super.onDestroy()
    }

    fun tapSync(x: Float, y: Float, durationMs: Long = 50L): Boolean {
        val safeDuration = durationMs.coerceAtLeast(10L)
        val path = Path().apply { moveTo(x, y) }
        val stroke = GestureDescription.StrokeDescription(path, 0L, safeDuration)
        return dispatchGestureSync(stroke, safeDuration)
    }

    fun swipeSync(x1: Float, y1: Float, x2: Float, y2: Float, durationMs: Long = 120L): Boolean {
        val safeDuration = durationMs.coerceAtLeast(20L)
        val path = Path().apply {
            moveTo(x1, y1)
            lineTo(x2, y2)
        }
        val stroke = GestureDescription.StrokeDescription(path, 0L, safeDuration)
        return dispatchGestureSync(stroke, safeDuration)
    }

    private fun dispatchGestureSync(
        stroke: GestureDescription.StrokeDescription,
        durationMs: Long
    ): Boolean {
        val gesture = GestureDescription.Builder().addStroke(stroke).build()
        val latch = CountDownLatch(1)
        val succeeded = AtomicBoolean(false)

        val dispatched = dispatchGesture(
            gesture,
            object : GestureResultCallback() {
                override fun onCompleted(gestureDescription: GestureDescription?) {
                    succeeded.set(true)
                    latch.countDown()
                }

                override fun onCancelled(gestureDescription: GestureDescription?) {
                    succeeded.set(false)
                    latch.countDown()
                }
            },
            null
        )

        if (!dispatched) {
            return false
        }

        latch.await(durationMs + 250L, TimeUnit.MILLISECONDS)
        return succeeded.get()
    }

    fun pressBack(): Boolean {
        return performGlobalAction(GLOBAL_ACTION_BACK)
    }

    fun dumpUiTree(): String {
        val root = rootInActiveWindow ?: return "[]"
        val nodes = JSONArray()
        traverseNode(root, nodes, depth = 0)
        return nodes.toString()
    }

    private fun traverseNode(node: AccessibilityNodeInfo, array: JSONArray, depth: Int) {
        if (depth > 32) return

        val text = node.text?.toString()
        val desc = node.contentDescription?.toString()
        if (!text.isNullOrEmpty() || !desc.isNullOrEmpty()) {
            val bounds = Rect()
            node.getBoundsInScreen(bounds)
            array.put(
                JSONObject().apply {
                    put("text", text ?: "")
                    put("contentDescription", desc ?: "")
                    put("x", bounds.centerX())
                    put("y", bounds.centerY())
                    put("left", bounds.left)
                    put("top", bounds.top)
                    put("right", bounds.right)
                    put("bottom", bounds.bottom)
                }
            )
        }

        for (i in 0 until node.childCount) {
            val child = node.getChild(i) ?: continue
            traverseNode(child, array, depth + 1)
        }
    }
}
