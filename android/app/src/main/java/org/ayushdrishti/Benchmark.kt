package org.ayushdrishti

import android.app.ActivityManager
import android.content.Context
import android.graphics.BitmapFactory
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.util.Log
import org.json.JSONObject
import java.io.File

/**
 * Phone benchmark: [runs] full screenings of a bundled IDRiD test photo
 * (CC BY 4.0), after warm-up. Reports median per-stage and end-to-end latency, peak memory and the
 * battery charge used. Result: shown on screen, logged (adb logcat -s AyushBench) and written to
 * <app external files>/benchmark.json (adb pull).
 */
object Benchmark {
    fun run(context: Context, pipeline: Pipeline, runs: Int = 20, warmup: Int = 3): JSONObject {
        val bmp = context.assets.open("sample_fundus.jpg").use { BitmapFactory.decodeStream(it) }
        val px = IntArray(bmp.width * bmp.height).also { bmp.getPixels(it, 0, bmp.width, 0, 0, bmp.width, bmp.height) }
        val photo = Rgb(bmp.width, bmp.height, px)
        repeat(warmup) { pipeline.screen(photo, full = true) }

        val battery = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
        val chargeBefore = battery.getLongProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER)   // µAh
        val stages = mutableMapOf<String, MutableList<Long>>()
        val totals = mutableListOf<Long>()
        var peakNative = 0L
        val t0 = System.nanoTime()
        repeat(runs) {
            val s = System.nanoTime()
            val r = pipeline.screen(photo, full = true)
            totals += (System.nanoTime() - s) / 1_000_000
            val timings = when (r) { is Screening.Graded -> r.timingsMs; is Screening.Retake -> r.timingsMs }
            timings.forEach { (k, v) -> stages.getOrPut(k) { mutableListOf() } += v }
            peakNative = maxOf(peakNative, Debug.getNativeHeapAllocatedSize())
        }
        val seconds = (System.nanoTime() - t0) / 1e9
        val chargeAfter = battery.getLongProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER)
        val mem = Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val sys = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        fun median(v: List<Long>) = v.sorted()[v.size / 2]

        val out = JSONObject().apply {
            put("device", "${Build.MANUFACTURER} ${Build.MODEL}")
            put("soc", if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else "unknown (API < 31)")
            put("android_api", Build.VERSION.SDK_INT)
            put("cpu_cores", Runtime.getRuntime().availableProcessors())
            put("ram_total_mb", sys.totalMem / 1_048_576)
            put("runs", runs)
            put("median_total_ms", median(totals))
            put("median_stage_ms", JSONObject(stages.mapValues { median(it.value) }))
            put("throughput_per_min", runs / seconds * 60)
            put("peak_native_heap_mb", peakNative / 1_048_576.0)
            put("pss_total_mb", mem.totalPss / 1024.0)
            put("battery_charge_used_uah", chargeBefore - chargeAfter)
            put("battery_uah_per_screening", (chargeBefore - chargeAfter).toDouble() / runs)
            put("battery_note", "charge counter resolution is coarse on many phones; unplug the phone and use >= 20 runs")
        }
        Log.i("AyushBench", out.toString())
        context.getExternalFilesDir(null)?.let { File(it, "benchmark.json").writeText(out.toString(2)) }
        return out
    }
}
