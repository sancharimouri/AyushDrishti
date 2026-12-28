package org.ayushdrishti.ui

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import org.ayushdrishti.Eye
import org.ayushdrishti.Record
import org.ayushdrishti.Texts
import org.json.JSONArray
import kotlin.math.roundToInt

private fun gradeName(grades: JSONArray, k: Int) = if (Texts.lang == org.ayushdrishti.Lang.HI) Texts.gradesHi[k].first
    else grades.getJSONObject(k).getString("name")
private fun gradeAction(grades: JSONArray, k: Int) = if (Texts.lang == org.ayushdrishti.Lang.HI) Texts.gradesHi[k].second
    else grades.getJSONObject(k).getString("action")

/** A graded screening: outcome first, then the photo and heatmap, the grade, the score and the next step. */
@Composable
fun ResultScreen(rec: Record, photo: Bitmap?, heat: Bitmap?, grades: JSONArray, threshold: Float,
                 onBack: () -> Unit, onOtherEye: (() -> Unit)?, onDone: () -> Unit, onDelete: (() -> Unit)?) {
    val c = Ad.colors
    val tone = toneOf(rec.outcome)
    val eye = Texts[if (rec.patient.eye == Eye.RIGHT) "right_eye" else "left_eye"]
    val who = rec.patient.name.ifBlank { Texts["unnamed"] } + (if (rec.patient.age.isNotBlank()) ", ${rec.patient.age}" else "")
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        TopBar(Texts["result_title"], onBack, "$who · $eye · ${whenText(rec.time)}")
        Column(Modifier.padding(ScreenPadding), verticalArrangement = Arrangement.spacedBy(16.dp)) {
            // outcome banner
            Row(Modifier.fillMaxWidth().background(tone.bg, CardShape).padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(48.dp).clip(CircleShape).background(tone.fg), contentAlignment = Alignment.Center) {
                    Icon(tone.icon, null, tint = tone.bg, modifier = Modifier.size(28.dp))
                }
                Spacer(Modifier.width(14.dp))
                Column(Modifier.weight(1f)) {
                    Text(tone.label, style = MaterialTheme.typography.titleLarge, color = tone.fg)
                    Text(gradeAction(grades, rec.grade), style = MaterialTheme.typography.bodyMedium, color = tone.fg)
                }
            }

            // photo / heatmap
            var showHeat by remember { mutableStateOf(true) }
            AdCardColumn(padding = 12) {
                Box(Modifier.fillMaxWidth().aspectRatio(1f).clip(CardShape).background(Color.Black)) {
                    val img = if (showHeat) heat else photo
                    if (img != null) Image(img.asImageBitmap(), null, contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
                }
                ChoiceChips(listOf(false to Texts["photo"], true to Texts["heatmap"]), showHeat) { showHeat = it }
                if (showHeat) Text(Texts["heat_note"], style = MaterialTheme.typography.bodySmall, color = c.inkMuted)
            }

            // grade scale
            AdCardColumn {
                Text(Texts["est_grade"], style = MaterialTheme.typography.labelMedium, color = c.inkMuted)
                Text("${rec.grade} · ${gradeName(grades, rec.grade)}", style = MaterialTheme.typography.titleLarge, color = c.ink)
                GradeScale(rec.grade)
            }

            // referable score vs threshold
            AdCardColumn {
                Text(Texts["chance"], style = MaterialTheme.typography.labelMedium, color = c.inkMuted)
                Text("${(rec.pReferable * 100).roundToInt()}%", style = MaterialTheme.typography.displaySmall,
                     color = if (rec.referable) c.review else c.clear)
                ScoreBar(rec.pReferable, threshold, rec.referable)
                Text("${Texts["refer_line"]} ≥ ${(threshold * 100).roundToInt()}%", style = MaterialTheme.typography.bodySmall, color = c.inkMuted)
                if (!rec.referable) Text(Texts["not_rule_out"], style = MaterialTheme.typography.bodySmall, color = c.ink)
            }

            // grade probabilities
            AdCardColumn {
                Text(Texts["grade_probs"], style = MaterialTheme.typography.titleSmall, color = c.ink)
                for (k in 0 until 5) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("$k", style = MaterialTheme.typography.labelMedium, color = c.inkMuted, modifier = Modifier.width(18.dp))
                        Box(Modifier.weight(1f).height(10.dp).clip(PillShape).background(c.outline)) {
                            Box(Modifier.fillMaxWidth(rec.probs[k].coerceIn(0.01f, 1f)).height(10.dp).clip(PillShape)
                                    .background(if (k >= 2) c.review else c.clear))
                        }
                        Text("${(rec.probs[k] * 100).roundToInt()}%", style = MaterialTheme.typography.labelMedium, color = c.ink,
                             modifier = Modifier.width(48.dp).padding(start = 8.dp))
                    }
                }
            }

            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(AdIcons.Lock, null, tint = c.primary, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(8.dp))
                Text("${Texts["graded_in"]} ${"%.1f".format(rec.totalMs / 1000f)} s · ${Texts["nothing_uploaded"]}",
                     style = MaterialTheme.typography.bodySmall, color = c.inkMuted)
            }
            if (onOtherEye != null) PrimaryButton(Texts["other_eye"], onOtherEye, icon = AdIcons.Eye)
            SecondaryButton(Texts["done"], onDone)
            if (onDelete != null) TextButton(onClick = onDelete, modifier = Modifier.align(Alignment.CenterHorizontally)) {
                Icon(AdIcons.Trash, null, tint = c.danger, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text(Texts["delete"], color = c.danger)
            }
            Spacer(Modifier.height(8.dp))
        }
    }
}

/** Five coloured steps, 0 to 4, with the estimated grade marked; grades 2-4 sit on the referable side. */
@Composable
fun GradeScale(grade: Int) {
    val c = Ad.colors
    val fills = listOf(c.clearTint, c.clearTint, c.reviewTint, c.reviewTint, c.dangerTint)
    val marks = listOf(c.clear, c.clear, c.review, c.review, c.danger)
    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        for (k in 0 until 5) {
            val on = k == grade
            Box(Modifier.weight(1f).height(if (on) 40.dp else 32.dp).clip(RoundedTop).background(if (on) marks[k] else fills[k]),
                contentAlignment = Alignment.Center) {
                Text("$k", style = MaterialTheme.typography.labelLarge, fontWeight = FontWeight.Bold,
                     color = if (on) Color.White else marks[k])
            }
        }
    }
}

private val RoundedTop = androidx.compose.foundation.shape.RoundedCornerShape(8.dp)

/** Horizontal bar of P(referable) with a tick at the referral threshold τ. */
@Composable
fun ScoreBar(p: Float, tau: Float, referable: Boolean) {
    val c = Ad.colors
    Canvas(Modifier.fillMaxWidth().height(22.dp)) {
        val h = 12.dp.toPx(); val y = (size.height - h) / 2
        drawRoundRect(c.outline, Offset(0f, y), Size(size.width, h), CornerRadius(h / 2))
        drawRoundRect(if (referable) c.review else c.clear, Offset(0f, y), Size(size.width * p.coerceIn(0.02f, 1f), h), CornerRadius(h / 2))
        val x = size.width * tau
        drawLine(c.ink, Offset(x, 0f), Offset(x, size.height), strokeWidth = 2.5.dp.toPx())
    }
}

/** The photo could not be graded: why, what a good one looks like, and a one-tap retake. */
@Composable
fun RetakeScreen(reason: String, good: Bitmap, bad: Bitmap?, onRetake: () -> Unit, onGallery: () -> Unit, onBack: () -> Unit) {
    val c = Ad.colors
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        TopBar(Texts["out_retake"], onBack)
        Column(Modifier.padding(ScreenPadding), verticalArrangement = Arrangement.spacedBy(16.dp)) {
            AdCardColumn {
                Text(Texts["retake_why"], style = MaterialTheme.typography.titleMedium, color = c.ink)
                Text(Texts[reason], style = MaterialTheme.typography.bodyLarge, color = c.ink)
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Example(good, Texts["good_example"], true, Modifier.weight(1f))
                    if (bad != null) Example(bad, Texts["bad_example"], false, Modifier.weight(1f))
                }
            }
            PrimaryButton(Texts["retake_button"], onRetake, icon = AdIcons.Camera)
            SecondaryButton(Texts["choose_photo"], onGallery, icon = AdIcons.Image)
        }
    }
}

@Composable
private fun Example(img: Bitmap, label: String, good: Boolean, modifier: Modifier) {
    val c = Ad.colors
    Column(modifier, horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Box(contentAlignment = Alignment.Center) {
            Image(img.asImageBitmap(), null, modifier = Modifier.fillMaxWidth().aspectRatio(1f).clip(CircleShape))
            Canvas(Modifier.fillMaxWidth().aspectRatio(1f)) {
                drawCircle(if (good) c.primary else c.danger, size.minDimension / 2 - 2.dp.toPx(), style = Stroke(3.dp.toPx()))
            }
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(if (good) AdIcons.OutcomeClear else AdIcons.Close, null, tint = if (good) c.primary else c.danger, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(6.dp))
            Text(label, style = MaterialTheme.typography.labelLarge, color = if (good) c.primary else c.danger)
        }
    }
}
