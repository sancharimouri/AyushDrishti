package org.ayushdrishti.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.ayushdrishti.Lang
import org.ayushdrishti.R

/**
 * Colour tokens. Outcome colours carry meaning and are never derived from the wallpaper:
 * refer = review (amber-brown), urgent = danger (red), no referable DR = clear (blue), retake = grey.
 */
@Immutable
data class AdColors(
    val ground: Color, val surface: Color, val ink: Color, val inkMuted: Color,
    val outline: Color, val outlineStrong: Color,
    val primary: Color, val onPrimary: Color, val primaryTint: Color, val brandDeep: Color,
    val marigold: Color, val onMarigold: Color, val marigoldTint: Color, val onMarigoldTint: Color, val amber: Color,
    val review: Color, val reviewTint: Color, val clear: Color, val clearTint: Color,
    val retake: Color, val retakeTint: Color, val danger: Color, val onDanger: Color, val dangerTint: Color,
    val isDark: Boolean,
)

val LightAd = AdColors(
    ground = Color(0xFFF6F9F8), surface = Color(0xFFFFFFFF), ink = Color(0xFF0D1F1F), inkMuted = Color(0xFF4D6162),
    outline = Color(0xFFE2EAE7), outlineStrong = Color(0xFFA9C2BB),
    primary = Color(0xFF1B6E57), onPrimary = Color(0xFFFFFFFF), primaryTint = Color(0xFFDAF2EA), brandDeep = Color(0xFF04332A),
    marigold = Color(0xFFF2B233), onMarigold = Color(0xFF13241F), marigoldTint = Color(0xFFFEF2D9),
    onMarigoldTint = Color(0xFF5C3B0B), amber = Color(0xFFB27C10),
    review = Color(0xFF8A4206), reviewTint = Color(0xFFFDEBD9), clear = Color(0xFF1F4E99), clearTint = Color(0xFFE3ECFA),
    retake = Color(0xFF3A4A44), retakeTint = Color(0xFFE7ECEA), danger = Color(0xFFA3201B), onDanger = Color(0xFFFFFFFF),
    dangerTint = Color(0xFFFBE4E2), isDark = false,
)

val DarkAd = AdColors(
    ground = Color(0xFF0E1714), surface = Color(0xFF16211D), ink = Color(0xFFE4EDEA), inkMuted = Color(0xFFA7B8B2),
    outline = Color(0xFF2B3A35), outlineStrong = Color(0xFF4F6A63),
    primary = Color(0xFF7FD1B8), onPrimary = Color(0xFF00201A), primaryTint = Color(0xFF1D3B33), brandDeep = Color(0xFFCDEBDF),
    marigold = Color(0xFFF2B233), onMarigold = Color(0xFF13241F), marigoldTint = Color(0xFF3A2D10),
    onMarigoldTint = Color(0xFFF6D88F), amber = Color(0xFFE9B54C),
    review = Color(0xFFF5B37E), reviewTint = Color(0xFF3D2412), clear = Color(0xFFA9C4F5), clearTint = Color(0xFF17294A),
    retake = Color(0xFFC3CFCA), retakeTint = Color(0xFF26302D), danger = Color(0xFFFFB4AB), onDanger = Color(0xFF5C0A06),
    dangerTint = Color(0xFF441513), isDark = true,
)

private val LocalAd = staticCompositionLocalOf { LightAd }

object Ad {
    val colors: AdColors
        @Composable @ReadOnlyComposable get() = LocalAd.current
}

// Bundled fonts, so a phone-wide font (Samsung's handwriting fonts) can never restyle the app.
// Hindi: Noto Sans Devanagari merged with Noto Sans Latin (android/tools/make_hindi_font.py), SIL OFL 1.1.
val Poppins = FontFamily(
    Font(R.font.poppins_regular, FontWeight.Normal), Font(R.font.poppins_medium, FontWeight.Medium),
    Font(R.font.poppins_semibold, FontWeight.SemiBold), Font(R.font.poppins_bold, FontWeight.Bold),
)
val HindiSans = FontFamily(
    Font(R.font.ayush_hindi_regular, FontWeight.Normal), Font(R.font.ayush_hindi_medium, FontWeight.Medium),
    Font(R.font.ayush_hindi_semibold, FontWeight.SemiBold), Font(R.font.ayush_hindi_bold, FontWeight.Bold),
)

fun fontFor(lang: Lang) = if (lang == Lang.HI) HindiSans else Poppins

private fun style(size: Int, line: Int, weight: FontWeight = FontWeight.Normal) =
    TextStyle(fontWeight = weight, fontSize = size.sp, lineHeight = line.sp, letterSpacing = 0.sp)

/** The type scale. Hindi gets 1sp more and taller lines (matras above and below the letters). */
fun typographyFor(lang: Lang): Typography {
    val base = Typography(
        displaySmall = style(30, 38, FontWeight.SemiBold),
        headlineSmall = style(26, 32, FontWeight.SemiBold),
        titleLarge = style(20, 28, FontWeight.SemiBold),
        titleMedium = style(17, 24, FontWeight.SemiBold),
        titleSmall = style(15, 22, FontWeight.SemiBold),
        bodyLarge = style(16, 24),
        bodyMedium = style(14, 20),
        bodySmall = style(13, 18),
        labelLarge = style(15, 20, FontWeight.SemiBold),
        labelMedium = style(14, 18, FontWeight.SemiBold),
        labelSmall = style(12, 16, FontWeight.Medium),
    )
    val family = fontFor(lang)
    fun TextStyle.f() = if (lang == Lang.HI) copy(fontFamily = family, fontSize = (fontSize.value + 1).sp,
                                                    lineHeight = (lineHeight.value + 5).sp) else copy(fontFamily = family)
    return with(base) {
        copy(displayLarge = displayLarge.f(), displayMedium = displayMedium.f(), displaySmall = displaySmall.f(),
             headlineLarge = headlineLarge.f(), headlineMedium = headlineMedium.f(), headlineSmall = headlineSmall.f(),
             titleLarge = titleLarge.f(), titleMedium = titleMedium.f(), titleSmall = titleSmall.f(),
             bodyLarge = bodyLarge.f(), bodyMedium = bodyMedium.f(), bodySmall = bodySmall.f(),
             labelLarge = labelLarge.f(), labelMedium = labelMedium.f(), labelSmall = labelSmall.f())
    }
}

val ButtonShape = RoundedCornerShape(12.dp)
val CardShape = RoundedCornerShape(16.dp)
val PillShape = RoundedCornerShape(percent = 50)
val BottomBarShape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)
val ScreenPadding = 16.dp
val TouchTarget = 56.dp

/** A white card on a soft green shadow (light), or an outlined card (dark). */
@Composable
fun Modifier.adCard(shape: Shape = CardShape, color: Color = Ad.colors.surface): Modifier {
    val c = Ad.colors
    return if (c.isDark) border(1.dp, c.outline, shape).background(color, shape)
    else shadow(10.dp, shape, ambientColor = Color(0x330D3B30), spotColor = Color(0x330D3B30)).background(color, shape)
}

private fun AdColors.toMaterial() = (if (isDark) darkColorScheme() else lightColorScheme()).copy(
    primary = primary, onPrimary = onPrimary, primaryContainer = primaryTint, onPrimaryContainer = ink,
    secondary = primary, onSecondary = onPrimary, secondaryContainer = primaryTint, onSecondaryContainer = ink,
    tertiary = marigold, onTertiary = onMarigold, error = danger, onError = onDanger,
    errorContainer = dangerTint, onErrorContainer = ink, background = ground, onBackground = ink,
    surface = surface, onSurface = ink, surfaceVariant = surface, onSurfaceVariant = inkMuted,
    surfaceContainer = surface, surfaceContainerLow = surface, surfaceContainerHigh = surface,
    surfaceContainerHighest = surface, outline = outlineStrong, outlineVariant = outline,
)

@Composable
fun AdTheme(lang: Lang, dark: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    val colors = if (dark) DarkAd else LightAd
    CompositionLocalProvider(LocalAd provides colors) {
        MaterialTheme(
            colorScheme = colors.toMaterial(), typography = typographyFor(lang),
            shapes = Shapes(small = ButtonShape, medium = CardShape, large = CardShape, extraLarge = RoundedCornerShape(28.dp)),
            content = content,
        )
    }
}
