package org.ayushdrishti

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONObject
import java.nio.FloatBuffer
import kotlin.math.exp

/** Per-eye decision (app_config "eye"): REFER, BORDERLINE (grey zone: retake once, then refer) or RESCREEN. */
enum class Decision { REFER, BORDERLINE, RESCREEN }

/** What the screening returns. Never a diagnosis: a grade estimate plus what to do next. */
sealed class Screening {
    /** The photo can't be graded; [reason] is a Texts key saying how to retake it. */
    data class Retake(val reason: String, val timingsMs: Map<String, Long>) : Screening()

    data class Graded(
        val grade: Int,
        val probs: FloatArray,
        val pReferable: Float,
        val referable: Boolean,
        val cam: FloatArray,          // [camSize * camSize], >= 0
        val camSize: Int,
        val square: Rgb,              // the model's view of the retina (for the heatmap overlay)
        val timingsMs: Map<String, Long>,
        val decision: Decision = if (referable) Decision.REFER else Decision.RESCREEN,
    ) : Screening()
}

/**
 * The on-device pipeline, every step offline (assets from ml/export/export_app.py):
 *   1. retina crop -> pad square -> Lanczos resize (Preprocess, identical to training)
 *   2. quality stage 1: brightness + Laplacian-variance thresholds (app_config.json)
 *   3. preprocess.onnx: inference FDA to the training style + ImageNet normalisation
 *   4. dr_int8.onnx: INT8 MobileNetV3-Small, run on the photo and its mirror image (probabilities averaged)
 *   5. gradability.onnx: P(reject); refuses only when the DR model does NOT flag referable DR
 *   6. explain.onnx: Grad-CAM++ of the referable-DR score (closed form, no backprop); an attention aid only
 * Then [fuseEye] averages the eye's photos (ml/evaluate/referral_rules.py, "mean" rule) and applies the grey zone.
 */
class Pipeline(context: Context) {
    private val env = OrtEnvironment.getEnvironment()
    private val config = JSONObject(context.assets.open("app_config.json").bufferedReader().readText())
    val size = config.getInt("input_size")
    private val head = config.getString("head")
    val referableThreshold = config.getDouble("referable_threshold").toFloat()
    private val quality = config.getJSONObject("quality")
    private val stage1 = quality.optJSONObject("stage1")
    private val gradabilityThreshold = quality.getDouble("gradability_threshold").toFloat()
    val grades = config.getJSONArray("grades")
    private val eye = config.optJSONObject("eye")
    val photosPerEye = eye?.optInt("photos", 1) ?: 1
    private val flip = eye?.optBoolean("flip", false) ?: false
    /** Eye-level referral threshold; with the grey zone on, scores in [greyLo, greyHi) mean "retake once". */
    val eyeThreshold = eye?.optDouble("refer_threshold")?.toFloat() ?: referableThreshold
    private val grey = eye?.optBoolean("grey_zone", false) ?: false
    val greyLo = if (grey) eye!!.getDouble("grey_lo").toFloat() else eyeThreshold
    val greyHi = if (grey) eye!!.getDouble("grey_hi").toFloat() else eyeThreshold

    private val ctx = context.applicationContext

    private fun session(name: String, entries: JSONObject? = null): OrtSession =
        env.createSession(ctx.assets.open(name).use { it.readBytes() },
                          OrtSession.SessionOptions().apply {
                              setIntraOpNumThreads(4)
                              entries?.keys()?.forEach { addConfigEntry(it, entries.getString(it)) }
                          })

    private val pre by lazy { session("preprocess.onnx") }
    // weight-only INT8 build: app_config "dr_session_config" folds the int8 weights to float once at load
    private val dr by lazy { session("dr_int8.onnx", config.optJSONObject("dr_session_config")) }
    private val explain by lazy { session("explain.onnx") }
    private val gate by lazy { session("gradability.onnx") }

    private fun run(s: OrtSession, input: FloatArray, shape: LongArray): OrtSession.Result {
        val name = s.inputNames.first()
        OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape).use { t -> return s.run(mapOf(name to t)) }
    }

    private fun stage1Reason(stats: FloatArray): String? {
        val s = stage1 ?: return null
        if (!s.has("brightness_min")) return null
        return when {
            stats[0] < s.getDouble("brightness_min") -> "retake_dark"
            stats[0] > s.getDouble("brightness_max") -> "retake_bright"
            stats[1] < s.getDouble("lapvar_min") -> "retake_blur"
            else -> null
        }
    }

    /** [full]: never stop early (benchmark mode times every stage even on a photo that would be refused). */
    /** [onStage] is called with each stage's name (Texts "step_<name>") just before it runs: the app's progress list. */
    fun screen(photo: Rgb, full: Boolean = false, onStage: (String) -> Unit = {}): Screening {
        val t = linkedMapOf<String, Long>()
        var t0 = System.nanoTime()
        fun lap(k: String) { val n = System.nanoTime(); t[k] = (n - t0) / 1_000_000; t0 = n }

        onStage("preprocess")
        if (Preprocess.retinaBox(photo) == null && !full) return Screening.Retake("retake_no_retina", t)
        val square = Preprocess.toModelSquare(photo, size)
        lap("preprocess")
        onStage("quality_stage1")
        val retake1 = stage1Reason(Preprocess.qualityStats(square))
        if (retake1 != null && !full) return Screening.Retake(retake1, t)
        lap("quality_stage1")

        onStage("fda")
        val x = run(pre, Preprocess.toChw01(square), longArrayOf(1, 3, size.toLong(), size.toLong())).use { r ->
            (r[0] as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } }
        }
        lap("fda")
        onStage("dr_int8")
        val (logits, features, fshape) = run(dr, x, longArrayOf(1, 3, size.toLong(), size.toLong())).use { r ->
            val l = (r[0] as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } }
            val ft = r[1] as OnnxTensor
            val f = ft.floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } }
            Triple(l, f, ft.info.shape)
        }
        var probs = gradeProbs(logits)
        if (flip) {   // test-time flip: mirror the FDA-mapped tensor (as ml/evaluate/int8_model.py), average the probabilities
            val pm = run(dr, mirror(x, size), longArrayOf(1, 3, size.toLong(), size.toLong())).use { r ->
                gradeProbs((r[0] as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } })
            }
            probs = FloatArray(5) { (probs[it] + pm[it]) / 2 }
        }
        lap("dr_int8")   // both grader passes (photo + mirror)
        val pRef = probs[2] + probs[3] + probs[4]
        val referable = pRef >= referableThreshold   // per-photo threshold: only for the gate's safety rule
        val grade = gradeOf(probs)

        onStage("quality_stage2")
        val g = Preprocess.toGradability(square)
        val pReject = run(gate, Preprocess.toChwNormalised(g), longArrayOf(1, 3, g.h.toLong(), g.w.toLong())).use { r ->
            val l = (r[0] as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } }
            l[1]   // `probs` is already a probability
        }
        lap("quality_stage2")
        if (pReject >= gradabilityThreshold && !referable && !full) {
            return Screening.Retake("retake_ungradable", t)
        }
        onStage("gradcam")
        val cam = run(explain, features, fshape).use { r ->
            (r[0] as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } }
        }
        lap("gradcam")
        return Screening.Graded(grade, probs, pRef, referable, cam, fshape[3].toInt(), square, t)
    }

    /**
     * One eye from its photos: mean grade probabilities (ml/evaluate/analysis.py, fuse), the eye threshold and the grey zone.
     * The heatmap and picture shown are those of the photo with the highest referable score.
     */
    fun fuseEye(photos: List<Screening.Graded>): Screening.Graded {
        val probs = FloatArray(5) { k -> photos.sumOf { it.probs[k].toDouble() }.toFloat() / photos.size }
        val s = probs[2] + probs[3] + probs[4]
        val decision = when {
            s >= greyHi -> Decision.REFER
            s >= greyLo -> Decision.BORDERLINE
            else -> Decision.RESCREEN
        }
        val timings = linkedMapOf<String, Long>()
        photos.forEach { p -> p.timingsMs.forEach { (k, v) -> timings[k] = (timings[k] ?: 0) + v } }
        return photos.maxBy { it.pReferable }.copy(grade = gradeOf(probs), probs = probs, pReferable = s,
            referable = decision != Decision.RESCREEN, decision = decision, timingsMs = timings)
    }

    /** CORAL: number of thresholds k with P(grade > k) > 0.5; softmax head: the most likely grade. */
    private fun gradeOf(probs: FloatArray): Int =
        if (head == "ce") probs.indices.maxBy { probs[it] }
        else (0 until 4).count { k -> (k + 1 until 5).sumOf { probs[it].toDouble() } > 0.5 }

    /** [1,3,s,s] CHW tensor mirrored left-right. */
    private fun mirror(x: FloatArray, s: Int) = FloatArray(x.size) { i -> val r = i / s; x[r * s + (s - 1 - i % s)] }

    private fun sigmoid(v: Float) = 1f / (1f + exp(-v))

    private fun softmax(v: FloatArray): FloatArray {
        val m = v.max()
        val e = v.map { exp((it - m).toDouble()) }
        val s = e.sum()
        return FloatArray(v.size) { (e[it] / s).toFloat() }
    }

    /** [5] class probabilities from either head (models.grade_probs). */
    fun gradeProbs(logits: FloatArray): FloatArray {
        if (head == "ce") return softmax(logits)
        val gt = logits.map { sigmoid(it) }
        return FloatArray(5) { k ->
            val upper = if (k == 0) 1f else gt[k - 1]
            val lower = if (k == 4) 0f else gt[k]
            maxOf(0f, upper - lower)
        }
    }
}
