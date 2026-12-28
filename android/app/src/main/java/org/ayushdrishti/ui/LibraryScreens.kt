package org.ayushdrishti.ui

import android.graphics.Bitmap
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.unit.dp
import org.ayushdrishti.Lang
import org.ayushdrishti.Record
import org.ayushdrishti.Texts
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun HistoryScreen(records: List<Record>, thumb: (String) -> Bitmap?, onOpen: (Record) -> Unit) {
    val c = Ad.colors
    val loc = if (Texts.lang == Lang.HI) Locale.forLanguageTag("hi-IN") else Locale.ENGLISH
    val byDay = records.groupBy { SimpleDateFormat("EEEE, d MMMM", loc).format(Date(it.time)) }
    LazyColumn(Modifier.fillMaxSize()) {
        item { TopBar(Texts["history_title"], null, Texts["history_sub"]) }
        if (records.isEmpty()) item {
            Text(Texts["no_screenings"], style = MaterialTheme.typography.bodyLarge, color = c.inkMuted,
                 modifier = Modifier.padding(ScreenPadding + 2.dp))
        }
        byDay.forEach { (day, recs) ->
            item {
                Text(day, style = MaterialTheme.typography.labelMedium, color = c.inkMuted,
                     modifier = Modifier.padding(start = ScreenPadding + 2.dp, top = 18.dp, bottom = 8.dp))
            }
            item {
                Column(Modifier.padding(horizontal = ScreenPadding).fillMaxWidth().adCard()) {
                    recs.forEachIndexed { i, r ->
                        if (i > 0) Box(Modifier.fillMaxWidth().padding(horizontal = 16.dp).height(1.dp).background(c.outline))
                        RecordRow(r, thumb(r.id)) { onOpen(r) }
                    }
                }
            }
        }
        item { Spacer(Modifier.height(16.dp)) }
    }
}

@Composable
fun LearnScreen(onBack: (() -> Unit)?) {
    val c = Ad.colors
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        TopBar(Texts["learn_title"], onBack, Texts["learn_intro"])
        Column(Modifier.padding(ScreenPadding), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            val steps: List<Triple<ImageVector, String, String>> = listOf(
                Triple(AdIcons.Eye, "l1t", "l1b"), Triple(AdIcons.Flash, "l2t", "l2b"), Triple(AdIcons.Image, "l3t", "l3b"),
                Triple(AdIcons.Chip, "l4t", "l4b"), Triple(AdIcons.OutcomeClear, "l5t", "l5b"), Triple(AdIcons.Info, "l6t", "l6b"))
            steps.forEach { (icon, t, b) ->
                Row(Modifier.fillMaxWidth().adCard().padding(16.dp)) {
                    Box(Modifier.size(40.dp).clip(CircleShape).background(c.primaryTint), contentAlignment = Alignment.Center) {
                        Icon(icon, null, tint = c.primary, modifier = Modifier.size(20.dp))
                    }
                    Spacer(Modifier.width(14.dp))
                    Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text(Texts[t], style = MaterialTheme.typography.titleSmall, color = c.ink)
                        Text(Texts[b], style = MaterialTheme.typography.bodyMedium, color = c.inkMuted)
                    }
                }
            }
            Spacer(Modifier.height(6.dp))
            SectionTitle(Texts["grades_title"])
            AdCardColumn {
                Texts.gradeHints.forEachIndexed { k, hint ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        GradeDot(k)
                        Spacer(Modifier.width(12.dp))
                        Column {
                            Text(if (Texts.lang == Lang.HI) Texts.gradesHi[k].first else GRADE_NAMES[k],
                                 style = MaterialTheme.typography.titleSmall, color = c.ink)
                            Text(Texts.pick(hint), style = MaterialTheme.typography.bodySmall, color = c.inkMuted)
                        }
                    }
                }
                Text(Texts["refer_rule"], style = MaterialTheme.typography.bodyMedium, color = c.ink)
            }
            Spacer(Modifier.height(8.dp))
        }
    }
}

private val GRADE_NAMES = listOf("No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR")

@Composable
private fun GradeDot(k: Int) {
    val c = Ad.colors
    val (fg, bg) = when (k) { 0, 1 -> c.clear to c.clearTint; 2, 3 -> c.review to c.reviewTint; else -> c.danger to c.dangerTint }
    Box(Modifier.size(34.dp).clip(CircleShape).background(bg), contentAlignment = Alignment.Center) {
        Text("$k", style = MaterialTheme.typography.labelLarge, color = fg)
    }
}

/** Settings and about: language, phone benchmark, model facts, privacy, clearing data. */
@Composable
fun SettingsScreen(
    lang: Lang, onLang: (Lang) -> Unit, modelFacts: List<Pair<String, String>>, benchmarkMs: Long?, benchmarking: Boolean,
    onBenchmark: () -> Unit, onClear: () -> Unit, version: String,
) {
    val c = Ad.colors
    var confirm by remember { mutableStateOf(false) }
    var cleared by remember { mutableStateOf(false) }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        TopBar(Texts["settings_title"], null)
        Column(Modifier.padding(ScreenPadding), verticalArrangement = Arrangement.spacedBy(14.dp)) {
            AdCardColumn {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(Texts["language"], style = MaterialTheme.typography.titleSmall, color = c.ink, modifier = Modifier.weight(1f))
                    LanguageToggle(lang, onLang)
                }
            }
            AdCardColumn {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(AdIcons.Speed, null, tint = c.primary)
                    Spacer(Modifier.width(12.dp))
                    Column(Modifier.weight(1f)) {
                        Text(Texts["benchmark"], style = MaterialTheme.typography.titleSmall, color = c.ink)
                        Text(Texts["benchmark_sub"], style = MaterialTheme.typography.bodySmall, color = c.inkMuted)
                    }
                }
                when {
                    benchmarking -> Row(verticalAlignment = Alignment.CenterVertically) {
                        CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.5.dp)
                        Spacer(Modifier.width(10.dp))
                        Text(Texts["bench_running"], style = MaterialTheme.typography.bodyMedium, color = c.ink)
                    }
                    benchmarkMs != null -> Text("${"%.2f".format(benchmarkMs / 1000f)} s ${Texts["bench_result"]}",
                                                style = MaterialTheme.typography.titleMedium, color = c.primary)
                }
                SecondaryButton(Texts["benchmark"], onBenchmark, enabled = !benchmarking)
            }
            AdCardColumn {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(AdIcons.Chip, null, tint = c.primary)
                    Spacer(Modifier.width(12.dp))
                    Text(Texts["about_models"], style = MaterialTheme.typography.titleSmall, color = c.ink)
                }
                modelFacts.forEach { (k, v) ->
                    Row {
                        Text(k, style = MaterialTheme.typography.bodyMedium, color = c.inkMuted, modifier = Modifier.weight(1f))
                        Text(v, style = MaterialTheme.typography.bodyMedium, color = c.ink)
                    }
                }
            }
            AdCardColumn {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(AdIcons.Lock, null, tint = c.primary)
                    Spacer(Modifier.width(12.dp))
                    Text(Texts["privacy_title"], style = MaterialTheme.typography.titleSmall, color = c.ink)
                }
                Text(Texts["privacy_body"], style = MaterialTheme.typography.bodyMedium, color = c.inkMuted)
                if (cleared) Text(Texts["cleared"], style = MaterialTheme.typography.bodyMedium, color = c.primary)
                SecondaryButton(if (confirm) Texts["confirm_clear"] else Texts["clear_history"], {
                    if (confirm) { onClear(); confirm = false; cleared = true } else confirm = true
                }, icon = AdIcons.Trash)
            }
            Text(Texts["disclaimer"], style = MaterialTheme.typography.bodySmall, color = c.inkMuted)
            Text("${Texts["version"]} $version · Poppins, Noto Sans (SIL OFL 1.1) · IDRiD sample (CC BY 4.0)",
                 style = MaterialTheme.typography.bodySmall, color = c.inkMuted)
            Spacer(Modifier.height(8.dp))
        }
    }
}
