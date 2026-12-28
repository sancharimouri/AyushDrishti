package org.ayushdrishti

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * The training preprocessing (ml/ayush/data.py), ported pixel-for-pixel. Pure Kotlin on ARGB int
 * arrays so it runs in JVM unit tests (PreprocessTest compares it with Python/PIL output).
 *
 *   retina crop (PIL "L" luminance > 10, bounding box, skipped if < 10% of the frame)
 *   -> pad to square with black (never stretch) -> resize with PIL's Lanczos -> [0,1] CHW
 */
class Rgb(val w: Int, val h: Int, val px: IntArray)   // px: 0xAARRGGBB, row-major

object Preprocess {
    const val RETINA_THRESHOLD = 10

    /** PIL convert("L"): ITU-R 601-2 luma in 16-bit fixed point, rounded (Imaging/Convert.c L24). */
    fun luma(p: Int): Int = ((p shr 16 and 255) * 19595 + (p shr 8 and 255) * 38470 + (p and 255) * 7471 + 0x8000) shr 16

    /** [left, top, right, bottom) of the illuminated retina, or null (same rule as retina_box). */
    fun retinaBox(img: Rgb, minAreaFraction: Double = 0.10): IntArray? {
        var top = -1; var bottom = -1; var left = Int.MAX_VALUE; var right = -1
        for (y in 0 until img.h) {
            var rowHit = false
            for (x in 0 until img.w) {
                if (luma(img.px[y * img.w + x]) > RETINA_THRESHOLD) {
                    rowHit = true
                    if (x < left) left = x
                    if (x > right) right = x
                }
            }
            if (rowHit) { if (top < 0) top = y; bottom = y }
        }
        if (top < 0) return null
        val area = (bottom - top + 1).toLong() * (right - left + 1)
        if (area < minAreaFraction * img.w * img.h) return null
        return intArrayOf(left, top, right + 1, bottom + 1)
    }

    fun crop(img: Rgb, box: IntArray): Rgb {
        val (l, t, r, b) = box.toList()
        val out = IntArray((r - l) * (b - t))
        for (y in t until b) System.arraycopy(img.px, y * img.w + l, out, (y - t) * (r - l), r - l)
        return Rgb(r - l, b - t, out)
    }

    fun padSquare(img: Rgb): Rgb {
        val side = max(img.w, img.h)
        val out = IntArray(side * side) { 0xFF000000.toInt() }
        val ox = (side - img.w) / 2; val oy = (side - img.h) / 2
        for (y in 0 until img.h) System.arraycopy(img.px, y * img.w, out, (y + oy) * side + ox, img.w)
        return Rgb(side, side, out)
    }

    /** retina crop -> pad -> Lanczos resize: the image the model was trained on. */
    fun toModelSquare(img: Rgb, size: Int): Rgb {
        val box = retinaBox(img)
        val cropped = if (box != null) crop(img, box) else img
        return resize(padSquare(cropped), size, size, Filter.LANCZOS)
    }

    enum class Filter(val support: Double) { BILINEAR(1.0), LANCZOS(3.0) }

    private fun kernel(f: Filter, x: Double): Double = when (f) {
        Filter.BILINEAR -> max(0.0, 1.0 - abs(x))
        Filter.LANCZOS -> if (abs(x) >= 3.0) 0.0 else sinc(x) * sinc(x / 3.0)
    }

    private fun sinc(x: Double) = if (x == 0.0) 1.0 else sin(PI * x) / (PI * x)

    /** One axis of PIL's ImagingResample (antialiased: support grows with the downscale factor). */
    private fun coefficients(inSize: Int, outSize: Int, f: Filter): Pair<IntArray, Array<DoubleArray>> {
        val scale = inSize.toDouble() / outSize
        val filterScale = max(scale, 1.0)
        val support = f.support * filterScale
        val starts = IntArray(outSize)
        val weights = Array(outSize) { DoubleArray(0) }
        for (i in 0 until outSize) {
            val center = (i + 0.5) * scale
            val xmin = max((center - support + 0.5).toInt(), 0)
            val xmax = min((center + support + 0.5).toInt(), inSize)
            val w = DoubleArray(xmax - xmin) { k -> kernel(f, (k + xmin - center + 0.5) / filterScale) }
            val sum = w.sum()
            if (sum != 0.0) for (k in w.indices) w[k] /= sum
            starts[i] = xmin
            weights[i] = w
        }
        return starts to weights
    }

    private fun clip8(v: Double): Int = min(255, max(0, v.roundToInt()))

    /** Horizontal pass then vertical pass, rounding to 8 bits in between, as PIL does. */
    fun resize(img: Rgb, outW: Int, outH: Int, f: Filter): Rgb {
        val (hs, hw) = coefficients(img.w, outW, f)
        val tmp = IntArray(outW * img.h)
        for (y in 0 until img.h) for (x in 0 until outW) {
            var r = 0.0; var g = 0.0; var b = 0.0
            val w = hw[x]
            for (k in w.indices) {
                val p = img.px[y * img.w + hs[x] + k]
                r += w[k] * (p shr 16 and 255); g += w[k] * (p shr 8 and 255); b += w[k] * (p and 255)
            }
            tmp[y * outW + x] = (0xFF shl 24) or (clip8(r) shl 16) or (clip8(g) shl 8) or clip8(b)
        }
        val (vs, vw) = coefficients(img.h, outH, f)
        val out = IntArray(outW * outH)
        for (y in 0 until outH) for (x in 0 until outW) {
            var r = 0.0; var g = 0.0; var b = 0.0
            val w = vw[y]
            for (k in w.indices) {
                val p = tmp[(vs[y] + k) * outW + x]
                r += w[k] * (p shr 16 and 255); g += w[k] * (p shr 8 and 255); b += w[k] * (p and 255)
            }
            out[y * outW + x] = (0xFF shl 24) or (clip8(r) shl 16) or (clip8(g) shl 8) or clip8(b)
        }
        return Rgb(outW, outH, out)
    }

    /** (mean retina brightness, Laplacian variance inside the retina): quality_stats in data.py. */
    fun qualityStats(img: Rgb): FloatArray {
        val g = FloatArray(img.w * img.h) { luma(img.px[it]).toFloat() }
        val mask = BooleanArray(g.size) { g[it] > RETINA_THRESHOLD }
        val count = mask.count { it }
        if (count < 100) return floatArrayOf(0f, 0f)
        var sum = 0.0
        for (i in g.indices) if (mask[i]) sum += g[i]
        val w = img.w
        var n = 0; var mean = 0.0; var m2 = 0.0
        for (y in 1 until img.h - 1) for (x in 1 until w - 1) {
            val i = y * w + x
            if (mask[i] && mask[i - w] && mask[i + w] && mask[i - 1] && mask[i + 1]) {
                val lap = (-4 * g[i] + g[i - w] + g[i + w] + g[i - 1] + g[i + 1]).toDouble()
                n++; val d = lap - mean; mean += d / n; m2 += d * (lap - mean)
            }
        }
        return floatArrayOf((sum / count).toFloat(), if (n > 0) (m2 / n).toFloat() else 0f)
    }

    /** [1,3,H,W] float tensor in [0,1], RGB planar. */
    fun toChw01(img: Rgb): FloatArray {
        val hw = img.w * img.h
        val out = FloatArray(3 * hw)
        for (i in 0 until hw) {
            val p = img.px[i]
            out[i] = (p shr 16 and 255) / 255f
            out[hw + i] = (p shr 8 and 255) / 255f
            out[2 * hw + i] = (p and 255) / 255f
        }
        return out
    }

    private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)

    /** ImageNet-normalised CHW (for the gradability model, which has no preprocess graph). */
    fun toChwNormalised(img: Rgb): FloatArray {
        val x = toChw01(img)
        val hw = img.w * img.h
        for (c in 0 until 3) for (i in 0 until hw) x[c * hw + i] = (x[c * hw + i] - MEAN[c]) / STD[c]
        return x
    }

    /** Gradability gate input (ml/ayush/gate.py): retina crop -> bilinear resize to a square. */
    fun toGradability(square: Rgb, size: Int = 384): Rgb {
        val box = retinaBox(square)
        return resize(if (box != null) crop(square, box) else square, size, size, Filter.BILINEAR)
    }
}
