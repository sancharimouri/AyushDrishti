package org.ayushdrishti.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.selection.selectable
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import org.ayushdrishti.Lang
import org.ayushdrishti.Outcome
import org.ayushdrishti.Texts

@Composable
fun PrimaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, icon: ImageVector? = null, enabled: Boolean = true) {
    Button(onClick = onClick, enabled = enabled, shape = ButtonShape,
           modifier = modifier.fillMaxWidth().heightIn(min = TouchTarget)) {
        if (icon != null) { Icon(icon, null, Modifier.size(20.dp)); Spacer(Modifier.width(10.dp)) }
        Text(text, style = MaterialTheme.typography.labelLarge)
    }
}

@Composable
fun SecondaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, icon: ImageVector? = null, enabled: Boolean = true) {
    val c = Ad.colors
    OutlinedButton(onClick = onClick, enabled = enabled, shape = ButtonShape,
                   border = androidx.compose.foundation.BorderStroke(1.5.dp, c.outlineStrong),
                   colors = ButtonDefaults.outlinedButtonColors(contentColor = c.primary),
                   modifier = modifier.fillMaxWidth().heightIn(min = TouchTarget)) {
        if (icon != null) { Icon(icon, null, Modifier.size(20.dp)); Spacer(Modifier.width(10.dp)) }
        Text(text, style = MaterialTheme.typography.labelLarge)
    }
}

/** Foreground, tint, icon and words for an outcome: never colour alone. */
data class Tone(val fg: Color, val bg: Color, val icon: ImageVector, val label: String)

@Composable
fun toneOf(o: Outcome): Tone {
    val c = Ad.colors
    return when (o) {
        Outcome.URGENT -> Tone(c.danger, c.dangerTint, AdIcons.OutcomeUrgent, Texts["out_urgent"])
        Outcome.REFER -> Tone(c.review, c.reviewTint, AdIcons.OutcomeRefer, Texts["out_refer"])
        Outcome.CLEAR -> Tone(c.clear, c.clearTint, AdIcons.OutcomeClear, Texts["out_clear"])
        Outcome.RETAKE -> Tone(c.retake, c.retakeTint, AdIcons.OutcomeRetake, Texts["out_retake"])
    }
}

@Composable
fun OutcomePill(o: Outcome, modifier: Modifier = Modifier) {
    val t = toneOf(o)
    Row(modifier.semantics(mergeDescendants = true) {}.background(t.bg, PillShape).padding(start = 10.dp, end = 12.dp, top = 6.dp, bottom = 6.dp),
        verticalAlignment = Alignment.CenterVertically) {
        Icon(t.icon, null, tint = t.fg, modifier = Modifier.size(16.dp))
        Spacer(Modifier.width(6.dp))
        Text(t.label, color = t.fg, style = MaterialTheme.typography.labelMedium, maxLines = 1)
    }
}

/** The one "not a diagnosis" line, pinned above the bottom bar on every screen; it cannot be dismissed. */
@Composable
fun SafetyBanner(onHowItWorks: (() -> Unit)?) {
    val c = Ad.colors
    Surface(color = c.marigoldTint, contentColor = c.onMarigoldTint,
            modifier = Modifier.fillMaxWidth().then(if (onHowItWorks != null) Modifier.clickable(role = Role.Button, onClick = onHowItWorks) else Modifier)) {
        Row(Modifier.heightIn(min = 44.dp).padding(horizontal = ScreenPadding, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Icon(AdIcons.AlertCircle, null, tint = c.amber, modifier = Modifier.size(18.dp))
            Text(Texts["safety"], style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f))
            if (onHowItWorks != null) Text(Texts["safety_link"] + " →", style = MaterialTheme.typography.labelMedium, color = c.primary)
        }
    }
}

/** EN / हिंदी switch; each label is drawn in its own script's font whatever the current language. */
@Composable
fun LanguageToggle(lang: Lang, onChange: (Lang) -> Unit, modifier: Modifier = Modifier) {
    val c = Ad.colors
    Row(modifier.adCard(PillShape)) {
        listOf(Lang.EN to "EN", Lang.HI to "हिंदी").forEach { (option, label) ->
            val selected = option == lang
            Box(contentAlignment = Alignment.Center,
                modifier = Modifier.height(44.dp).widthIn(min = 58.dp).clip(PillShape)
                    .selectable(selected = selected, role = Role.RadioButton) { onChange(option) }
                    .padding(3.dp).clip(PillShape).background(if (selected) c.primary else Color.Transparent)
                    .padding(horizontal = 14.dp)) {
                Text(label, color = if (selected) c.onPrimary else c.brandDeep, style = MaterialTheme.typography.labelMedium,
                     fontFamily = fontFor(option))
            }
        }
    }
}

enum class Tab(val key: String, val icon: ImageVector, val selectedIcon: ImageVector = icon) {
    HOME("nav_home", AdIcons.Home, AdIcons.HomeFilled), HISTORY("nav_history", AdIcons.History),
    LEARN("nav_learn", AdIcons.Learn), SETTINGS("nav_settings", AdIcons.Settings),
}

@Composable
fun BottomBar(selected: Tab?, onSelect: (Tab) -> Unit) {
    val c = Ad.colors
    NavigationBar(modifier = Modifier.adCard(BottomBarShape), containerColor = Color.Transparent, tonalElevation = 0.dp) {
        Tab.entries.forEach { tab ->
            val on = tab == selected
            NavigationBarItem(selected = on, onClick = { onSelect(tab) },
                icon = { Icon(if (on) tab.selectedIcon else tab.icon, null) },
                label = { Text(Texts[tab.key], style = MaterialTheme.typography.labelSmall,
                               fontWeight = if (on) FontWeight.SemiBold else FontWeight.Medium, maxLines = 1) },
                alwaysShowLabel = true,
                colors = NavigationBarItemDefaults.colors(selectedIconColor = c.primary, selectedTextColor = c.primary,
                    indicatorColor = c.primaryTint, unselectedIconColor = c.inkMuted, unselectedTextColor = c.inkMuted))
        }
    }
}

/** Back arrow, page title, optional subtitle. */
@Composable
fun TopBar(title: String, onBack: (() -> Unit)?, subtitle: String? = null, trailing: @Composable () -> Unit = {}) {
    val c = Ad.colors
    Row(Modifier.fillMaxWidth().padding(start = 4.dp, end = ScreenPadding, top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
        if (onBack != null) IconButton(onClick = onBack) { Icon(AdIcons.Back, Texts["back"], tint = c.ink) }
        else Spacer(Modifier.width(12.dp))
        Spacer(Modifier.weight(1f))
        trailing()
    }
    Column(Modifier.padding(horizontal = ScreenPadding + 2.dp)) {
        Text(title, style = MaterialTheme.typography.headlineSmall, color = c.ink, modifier = Modifier.semantics { heading() })
        if (subtitle != null) Text(subtitle, style = MaterialTheme.typography.bodyMedium, color = c.inkMuted)
    }
}

@Composable
fun SectionTitle(text: String, modifier: Modifier = Modifier) {
    Text(text, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Medium, color = Ad.colors.ink,
         modifier = modifier.semantics { heading() })
}

@Composable
fun AdCardColumn(modifier: Modifier = Modifier, padding: Int = 16, content: @Composable () -> Unit) {
    Column(modifier.fillMaxWidth().adCard().padding(padding.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) { content() }
}

/** Single-choice chips. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun <T> ChoiceChips(options: List<Pair<T, String>>, selected: T?, onSelect: (T) -> Unit) {
    val c = Ad.colors
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        options.forEach { (value, label) ->
            val on = value == selected
            Box(Modifier.heightIn(min = 48.dp).clip(ButtonShape)
                    .background(if (on) c.primaryTint else Color.Transparent)
                    .border(1.5.dp, if (on) c.primary else c.outlineStrong, ButtonShape)
                    .selectable(selected = on, role = Role.RadioButton) { onSelect(value) }
                    .padding(horizontal = 16.dp), contentAlignment = Alignment.Center) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    if (on) { Icon(AdIcons.Check, null, tint = c.primary, modifier = Modifier.size(16.dp)); Spacer(Modifier.width(6.dp)) }
                    Text(label, style = MaterialTheme.typography.labelLarge, color = if (on) c.primary else c.ink)
                }
            }
        }
    }
}

/** Small rounded label with an icon, e.g. "Works without internet". */
@Composable
fun Badge(icon: ImageVector, text: String) {
    val c = Ad.colors
    Row(Modifier.background(c.primaryTint, PillShape).padding(horizontal = 10.dp, vertical = 5.dp), verticalAlignment = Alignment.CenterVertically) {
        Icon(icon, null, tint = c.primary, modifier = Modifier.size(14.dp))
        Spacer(Modifier.width(6.dp))
        Text(text, style = MaterialTheme.typography.labelSmall, color = c.brandDeep)
    }
}
