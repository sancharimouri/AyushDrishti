package org.ayushdrishti.ui

import android.graphics.Bitmap
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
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
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import org.ayushdrishti.Eye
import org.ayushdrishti.Lang
import org.ayushdrishti.R
import org.ayushdrishti.Record
import org.ayushdrishti.Texts
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale

@Composable
fun HomeScreen(
    lang: Lang, onLang: (Lang) -> Unit, ready: Boolean, error: String?, records: List<Record>,
    thumb: (String) -> Bitmap?, onStart: () -> Unit, onOpen: (Record) -> Unit, onHistory: () -> Unit, onLearn: () -> Unit,
) {
    val c = Ad.colors
    Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState())) {
        // hero: a landscape with the brand on it
        Box(Modifier.fillMaxWidth().height(230.dp)) {
            Image(painterResource(if (c.isDark) R.drawable.bg_home_hero_dark else R.drawable.bg_home_hero), null,
                  contentScale = ContentScale.Crop, modifier = Modifier.matchParentSize())
            Column(Modifier.padding(horizontal = ScreenPadding + 2.dp, vertical = 14.dp)) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text(buildAnnotatedString {
                        withStyle(SpanStyle(fontWeight = FontWeight.Normal)) { append("Ayush") }
                        withStyle(SpanStyle(fontWeight = FontWeight.Bold)) { append("Drishti") }
                    }, style = MaterialTheme.typography.headlineSmall, color = c.brandDeep, fontFamily = Poppins)
                    Spacer(Modifier.weight(1f))
                    LanguageToggle(lang, onLang)
                }
                Spacer(Modifier.height(14.dp))
                Text(Texts["greeting"], style = MaterialTheme.typography.titleLarge, color = c.brandDeep)
                Text(Texts["home_sub"], style = MaterialTheme.typography.bodyMedium, color = c.inkMuted,
                     modifier = Modifier.fillMaxWidth(0.68f))   // keep clear of the moon in the hero art
                Spacer(Modifier.height(10.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Badge(AdIcons.CloudOff, Texts["badge_offline"])
                    Badge(AdIcons.Lock, Texts["badge_private"])
                }
            }
        }

        Column(Modifier.padding(horizontal = ScreenPadding), verticalArrangement = Arrangement.spacedBy(18.dp)) {
            if (!ready) Text("${Texts["models_missing"]} ${error ?: ""}", color = c.danger, style = MaterialTheme.typography.bodyMedium)

            // the main action
            AdCardColumn(padding = 18) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Image(painterResource(if (c.isDark) R.drawable.ic_check_eye_dark else R.drawable.ic_check_eye), null,
                          modifier = Modifier.size(56.dp))
                    Spacer(Modifier.width(14.dp))
                    Text(Texts["start_title"], style = MaterialTheme.typography.titleLarge, color = c.ink)
                }
                Text(Texts["start_body"], style = MaterialTheme.typography.bodyMedium, color = c.inkMuted)
                PrimaryButton(Texts["start_button"], onStart, icon = AdIcons.Camera, enabled = ready)
            }

            // today at a glance
            val start = Calendar.getInstance().apply { set(Calendar.HOUR_OF_DAY, 0); set(Calendar.MINUTE, 0); set(Calendar.SECOND, 0) }.timeInMillis
            val today = records.filter { it.time >= start }
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                StatCard(Texts["today"], today.size.toString(), Texts["screened"], Modifier.weight(1f))
                StatCard(Texts["today"], today.count { it.referable }.toString(), Texts["referred"], Modifier.weight(1f), alert = true)
            }

            Row(verticalAlignment = Alignment.CenterVertically) {
                SectionTitle(Texts["recent"], Modifier.weight(1f))
                if (records.isNotEmpty()) TextButton(onClick = onHistory) { Text(Texts["see_all"], color = c.primary) }
            }
            if (records.isEmpty()) {
                Text(Texts["no_screenings"], style = MaterialTheme.typography.bodyMedium, color = c.inkMuted)
            } else {
                Column(Modifier.fillMaxWidth().adCard()) {
                    records.take(3).forEachIndexed { i, r ->
                        if (i > 0) Box(Modifier.fillMaxWidth().padding(horizontal = 16.dp).height(1.dp).background(c.outline))
                        RecordRow(r, thumb(r.id), onClick = { onOpen(r) })
                    }
                }
            }

            // learn
            Row(Modifier.fillMaxWidth().adCard().clickable(onClick = onLearn).padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(44.dp).clip(CircleShape).background(c.primaryTint), contentAlignment = Alignment.Center) {
                    Icon(AdIcons.Learn, null, tint = c.primary)
                }
                Spacer(Modifier.width(14.dp))
                Column(Modifier.weight(1f)) {
                    Text(Texts["learn_card_title"], style = MaterialTheme.typography.titleSmall, color = c.ink)
                    Text(Texts["learn_card_body"], style = MaterialTheme.typography.bodySmall, color = c.inkMuted)
                }
                Icon(AdIcons.ChevronRight, null, tint = c.inkMuted)
            }
            Spacer(Modifier.height(8.dp))
        }
    }
}

@Composable
private fun StatCard(label: String, value: String, unit: String, modifier: Modifier, alert: Boolean = false) {
    val c = Ad.colors
    Column(modifier.adCard().padding(16.dp)) {
        Text(label, style = MaterialTheme.typography.labelSmall, color = c.inkMuted)
        Row(verticalAlignment = Alignment.Bottom) {
            Text(value, style = MaterialTheme.typography.displaySmall, color = if (alert && value != "0") c.review else c.ink)
            Spacer(Modifier.width(8.dp))
            Text(unit, style = MaterialTheme.typography.bodyMedium, color = c.inkMuted, modifier = Modifier.padding(bottom = 6.dp))
        }
    }
}

/** One screening in a list: round thumbnail, who and which eye, when, and the outcome pill. */
@Composable
fun RecordRow(r: Record, thumb: Bitmap?, onClick: () -> Unit) {
    val c = Ad.colors
    Row(Modifier.fillMaxWidth().clickable(onClick = onClick).padding(horizontal = 14.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(52.dp).clip(CircleShape).background(androidx.compose.ui.graphics.Color.Black)) {
            if (thumb != null) Image(thumb.asImageBitmap(), null, contentScale = ContentScale.Crop, modifier = Modifier.matchParentSize())
        }
        Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(r.patient.name.ifBlank { Texts["unnamed"] }, style = MaterialTheme.typography.titleSmall, color = c.ink, maxLines = 1)
            Text("${Texts[if (r.patient.eye == Eye.RIGHT) "right_eye" else "left_eye"]} · ${whenText(r.time)}",
                 style = MaterialTheme.typography.bodySmall, color = c.inkMuted, maxLines = 1)
            OutcomePill(r.outcome)
        }
    }
}

fun whenText(t: Long): String {
    val loc = if (Texts.lang == Lang.HI) Locale.forLanguageTag("hi-IN") else Locale.ENGLISH
    return SimpleDateFormat("d MMM, h:mm a", loc).format(Date(t))
}

