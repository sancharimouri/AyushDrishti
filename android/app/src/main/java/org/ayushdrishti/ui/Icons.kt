package org.ayushdrishti.ui

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.addPathNodes
import androidx.compose.ui.unit.dp

/**
 * Line icons on a 24-unit grid with a 2-unit round stroke; no icon library is needed. Draw with `Icon(...)`, which tints the stroke.
 */
object AdIcons {
    val Home = icon("Home", "M3 10.5L12 3l9 7.5V21h-6v-6H9v6H3z")
    val HomeFilled = icon("HomeFilled", "M3 10.5L12 3l9 7.5V20a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z", filled = true)
    val History = icon("History", circle(12f, 12f, 9f), "M12 7v5l3 2")
    val Learn = icon("Learn", "M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z", "M4 19.5V21h16")
    val Settings = icon(
        "Settings",
        "M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73" +
            "l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73" +
            "l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44" +
            "a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39" +
            "a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73" +
            "l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z",
        circle(12f, 12f, 3f),
    )
    val Back = icon("Back", "M15 6l-6 6 6 6")
    val ChevronRight = icon("ChevronRight", "M9 6l6 6-6 6")
    val Camera = icon("Camera", "M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z", circle(12f, 13.5f, 3.5f))
    val Image = icon("Image", "M4 4h16a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1z", circle(8.5f, 9f, 1.5f), "M21 15l-5-5L5 20")
    val Eye = icon("Eye", "M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z", circle(12f, 12f, 3f))
    val Flash = icon("Flash", "M13 2L4 14h7l-1 8 9-12h-7z")
    val Close = icon("Close", "M6 6l12 12M18 6L6 18")
    val CloudOff = icon("CloudOff", "M2 2l20 20", "M5.8 5.8A7 7 0 0 0 7 19h11a4 4 0 0 0 2.4-.8", "M9.5 4.4A7 7 0 0 1 17.7 10H18a4 4 0 0 1 3.5 6")
    val Lock = icon("Lock", "M5 11h14v10H5z", "M8 11V7a4 4 0 0 1 8 0v4")
    val Info = icon("Info", circle(12f, 12f, 10f), "M12 16v-4M12 8h.01")
    val AlertCircle = icon("AlertCircle", circle(12f, 12f, 10f), "M12 7v6M12 17h.01")
    val Check = icon("Check", "M5 12.5l4.5 4.5L19 7.5", stroke = 2.2f)
    val Trash = icon("Trash", "M4 7h16", "M10 11v6M14 11v6", "M6 7l1 13h10l1-13", "M9 7V4h6v3")
    val Speed = icon("Speed", "M12 14l4-4", "M3.3 16a9 9 0 1 1 17.4 0")
    val Chip = icon("Chip", "M7 7h10v10H7z", "M9 3v4M15 3v4M9 17v4M15 17v4M3 9h4M3 15h4M17 9h4M17 15h4")
    val Person = icon("Person", circle(12f, 8f, 4f), "M4 21a8 8 0 0 1 16 0")
    val Hospital = icon("Hospital", "M4 21V7l8-4 8 4v14z", "M12 9v6M9 12h6", "M9 21v-3h6v3")
    // Outcome glyphs: each outcome has its own shape, so a pill still reads with colour removed.
    val OutcomeRefer = icon("OutcomeRefer", circle(12f, 12f, 9f), "M12 7.5v5M12 16.5h.01", stroke = 2.2f)
    val OutcomeClear = icon("OutcomeClear", circle(12f, 12f, 9f), "M8.5 12l2.5 2.5 4.5-5", stroke = 2.2f)
    val OutcomeRetake = icon("OutcomeRetake", "M3 12a9 9 0 1 0 3-6.7", "M3 4v5h5", stroke = 2.2f)
    val OutcomeUrgent = icon("OutcomeUrgent", "M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z", "M12 9v4M12 17h.01", stroke = 2.2f)

    private fun circle(cx: Float, cy: Float, r: Float) = "M${cx - r} ${cy}a$r $r 0 1 0 ${2 * r} 0a$r $r 0 1 0 ${-2 * r} 0z"

    private fun icon(name: String, vararg paths: String, stroke: Float = 2f, filled: Boolean = false): ImageVector =
        ImageVector.Builder(name, 24.dp, 24.dp, 24f, 24f).apply {
            paths.forEach { d ->
                addPath(pathData = addPathNodes(d), fill = if (filled) SolidColor(Color.Black) else null,
                        stroke = SolidColor(Color.Black), strokeLineWidth = stroke,
                        strokeLineCap = StrokeCap.Round, strokeLineJoin = StrokeJoin.Round)
            }
        }.build()
}
