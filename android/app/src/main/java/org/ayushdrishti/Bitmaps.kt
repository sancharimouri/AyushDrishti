package org.ayushdrishti

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.net.Uri
import androidx.camera.core.ImageProxy
import kotlin.math.max

fun decodeUri(context: Context, uri: Uri): Bitmap? {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
    var sample = 1
    while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= 2048) sample *= 2   // keep >= 1024 px of retina
    return context.contentResolver.openInputStream(uri)?.use {
        BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })
    }
}

/** CameraX capture -> upright bitmap, longest side at most 2048. */
fun ImageProxy.upright(): Bitmap {
    val raw = toBitmap()
    val deg = imageInfo.rotationDegrees
    val b = if (deg == 0) raw else Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(deg.toFloat()) }, true)
    val scale = 2048f / max(b.width, b.height)
    return if (scale < 1f) Bitmap.createScaledBitmap(b, (b.width * scale).toInt(), (b.height * scale).toInt(), true) else b
}

fun Bitmap.toRgb(): Rgb {
    val argb = if (config == Bitmap.Config.ARGB_8888) this else copy(Bitmap.Config.ARGB_8888, false)
    val px = IntArray(argb.width * argb.height)
    argb.getPixels(px, 0, argb.width, 0, 0, argb.width, argb.height)
    return Rgb(argb.width, argb.height, px)
}

fun Rgb.toBitmap(): Bitmap = Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)

/** Heatmap (bilinear-upsampled CAM, normalised to its max, jet-like colours) blended over the retina. */
fun overlay(img: Rgb, cam: FloatArray, s: Int): Bitmap {
    val peak = cam.maxOrNull()?.takeIf { it > 0f } ?: 1f
    val out = IntArray(img.px.size)
    for (y in 0 until img.h) for (x in 0 until img.w) {
        val fx = ((x + 0.5f) * s / img.w - 0.5f).coerceIn(0f, s - 1f)
        val fy = ((y + 0.5f) * s / img.h - 0.5f).coerceIn(0f, s - 1f)
        val x0 = fx.toInt(); val y0 = fy.toInt(); val x1 = minOf(x0 + 1, s - 1); val y1 = minOf(y0 + 1, s - 1)
        val ax = fx - x0; val ay = fy - y0
        val v = ((cam[y0 * s + x0] * (1 - ax) + cam[y0 * s + x1] * ax) * (1 - ay) +
                 (cam[y1 * s + x0] * (1 - ax) + cam[y1 * s + x1] * ax) * ay) / peak
        val r = (255 * (1.5f - kotlin.math.abs(4 * v - 3))).coerceIn(0f, 255f)
        val g = (255 * (1.5f - kotlin.math.abs(4 * v - 2))).coerceIn(0f, 255f)
        val b = (255 * (1.5f - kotlin.math.abs(4 * v - 1))).coerceIn(0f, 255f)
        val p = img.px[y * img.w + x]
        val a = 0.45f * v
        fun mix(c: Int, h: Float) = (c * (1 - a) + h * a).toInt().coerceIn(0, 255)
        out[y * img.w + x] = (0xFF shl 24) or (mix(p shr 16 and 255, r) shl 16) or (mix(p shr 8 and 255, g) shl 8) or mix(p and 255, b)
    }
    return Bitmap.createBitmap(out, img.w, img.h, Bitmap.Config.ARGB_8888)
}

/** IDRiD_139 (grade 0, well exposed; IDRiD CC BY 4.0) as a retina square: the app's "a good photo looks like this". */
fun sampleSquare(context: Context): Bitmap {
    val bmp = context.assets.open("example_good.jpg").use { BitmapFactory.decodeStream(it) }
    return Preprocess.toModelSquare(bmp.toRgb(), 384).toBitmap()
}

/** Simulated faults of the good example, to show "not like this" next to each retake reason. */
fun badExample(good: Bitmap, reason: String): Bitmap? {
    val out = Bitmap.createBitmap(good.width, good.height, Bitmap.Config.ARGB_8888)
    val canvas = Canvas(out)
    val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    when (reason) {
        "retake_dark" -> paint.colorFilter = ColorMatrixColorFilter(ColorMatrix().apply { setScale(0.3f, 0.3f, 0.3f, 1f) })
        "retake_bright" -> paint.colorFilter = ColorMatrixColorFilter(ColorMatrix(floatArrayOf(
            1.9f, 0f, 0f, 0f, 40f, 0f, 1.9f, 0f, 0f, 40f, 0f, 0f, 1.9f, 0f, 40f, 0f, 0f, 0f, 1f, 0f)))
        "retake_blur", "retake_ungradable" -> {
            val small = Bitmap.createScaledBitmap(good, good.width / 14, good.height / 14, true)
            canvas.drawBitmap(Bitmap.createScaledBitmap(small, good.width, good.height, true), 0f, 0f, paint)
            return out
        }
        "retake_no_retina" -> {
            canvas.drawColor(android.graphics.Color.BLACK)
            val m = Matrix().apply { postScale(0.45f, 0.45f); postTranslate(good.width * 0.62f, good.height * 0.05f) }
            canvas.drawBitmap(good, m, paint)
            return out
        }
        else -> return null
    }
    canvas.drawBitmap(good, 0f, 0f, paint)
    return out
}
