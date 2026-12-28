package org.ayushdrishti

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

enum class Eye { RIGHT, LEFT }

/** What the health worker is told. Urgent = referable with an estimated grade of 3 or 4. */
enum class Outcome { URGENT, REFER, CLEAR, RETAKE }

fun outcomeOf(referable: Boolean, grade: Int) = when {
    referable && grade >= 3 -> Outcome.URGENT
    referable -> Outcome.REFER
    else -> Outcome.CLEAR
}

/** Who and which eye; everything optional except the eye. */
data class Patient(val name: String = "", val age: String = "", val eye: Eye = Eye.RIGHT, val diabetesYears: String = "")

/** One saved screening. Photos stay in the app's private storage; nothing is ever uploaded. */
data class Record(
    val id: String, val time: Long, val patient: Patient, val grade: Int, val probs: FloatArray,
    val pReferable: Float, val referable: Boolean, val totalMs: Long,
) {
    val outcome get() = outcomeOf(referable, grade)
}

/** Screenings saved as JSON + two JPEGs per screening in filesDir/screenings (private to the app, not backed up). */
class Store(context: Context) {
    private val dir = File(context.filesDir, "screenings").apply { mkdirs() }

    fun save(patient: Patient, r: Screening.Graded, photo: Bitmap, heat: Bitmap): Record {
        val rec = Record(UUID.randomUUID().toString().take(8), System.currentTimeMillis(), patient, r.grade, r.probs,
                         r.pReferable, r.referable, r.timingsMs.values.sum())
        File(dir, "${rec.id}_photo.jpg").outputStream().use { photo.compress(Bitmap.CompressFormat.JPEG, 90, it) }
        File(dir, "${rec.id}_heat.jpg").outputStream().use { heat.compress(Bitmap.CompressFormat.JPEG, 90, it) }
        File(dir, "${rec.id}.json").writeText(rec.toJson().toString())
        return rec
    }

    fun all(): List<Record> = dir.listFiles { f -> f.extension == "json" }.orEmpty()
        .mapNotNull { runCatching { fromJson(JSONObject(it.readText())) }.getOrNull() }
        .sortedByDescending { it.time }

    fun photo(id: String): Bitmap? = File(dir, "${id}_photo.jpg").takeIf { it.exists() }?.let { BitmapFactory.decodeFile(it.path) }
    fun heat(id: String): Bitmap? = File(dir, "${id}_heat.jpg").takeIf { it.exists() }?.let { BitmapFactory.decodeFile(it.path) }

    fun delete(id: String) = listOf("$id.json", "${id}_photo.jpg", "${id}_heat.jpg").forEach { File(dir, it).delete() }
    fun clear() = dir.listFiles().orEmpty().forEach { it.delete() }

    private fun Record.toJson() = JSONObject().apply {
        put("id", id); put("time", time); put("grade", grade); put("p_referable", pReferable.toDouble())
        put("referable", referable); put("total_ms", totalMs)
        put("probs", JSONArray(probs.map { it.toDouble() }))
        put("name", patient.name); put("age", patient.age); put("eye", patient.eye.name); put("diabetes_years", patient.diabetesYears)
    }

    private fun fromJson(o: JSONObject) = Record(
        o.getString("id"), o.getLong("time"),
        Patient(o.optString("name"), o.optString("age"), Eye.valueOf(o.optString("eye", "RIGHT")), o.optString("diabetes_years")),
        o.getInt("grade"), o.getJSONArray("probs").let { a -> FloatArray(a.length()) { a.getDouble(it).toFloat() } },
        o.getDouble("p_referable").toFloat(), o.getBoolean("referable"), o.optLong("total_ms"),
    )
}
