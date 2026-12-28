package org.ayushdrishti

import android.graphics.Bitmap
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.ayushdrishti.ui.Ad
import org.ayushdrishti.ui.AdTheme
import org.ayushdrishti.ui.BottomBar
import org.ayushdrishti.ui.CameraScreen
import org.ayushdrishti.ui.HistoryScreen
import org.ayushdrishti.ui.HomeScreen
import org.ayushdrishti.ui.LearnScreen
import org.ayushdrishti.ui.NewScreeningScreen
import org.ayushdrishti.ui.PrimaryButton
import org.ayushdrishti.ui.ProcessingScreen
import org.ayushdrishti.ui.ResultScreen
import org.ayushdrishti.ui.RetakeScreen
import org.ayushdrishti.ui.SafetyBanner
import org.ayushdrishti.ui.SettingsScreen
import org.ayushdrishti.ui.Tab
import org.ayushdrishti.ui.TopBar

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        val prefs = getSharedPreferences("ayushdrishti", MODE_PRIVATE)
        prefs.getString("lang", null)?.let { Texts.lang = Lang.valueOf(it) }
        setContent {
            var lang by remember { mutableStateOf(Texts.lang) }
            AdTheme(lang) {
                App(lang) { l -> Texts.lang = l; lang = l; prefs.edit().putString("lang", l.name).apply() }
            }
        }
    }
}

/** Screens above the four tabs. */
private sealed class Page {
    data object Tabs : Page()
    data object New : Page()
    data object Camera : Page()
    data object Working : Page()
    data class Result(val rec: Record, val fresh: Boolean) : Page()
    data class Retake(val reason: String) : Page()
    data object Learn : Page()
    data class Failed(val message: String) : Page()
}

private val STAGES = listOf("preprocess", "quality_stage1", "fda", "dr_int8", "quality_stage2", "gradcam")

@Composable
private fun App(lang: Lang, onLang: (Lang) -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val main = remember { Handler(Looper.getMainLooper()) }
    val pipeline = remember { runCatching { Pipeline(context) } }
    val store = remember { Store(context) }
    var records by remember { mutableStateOf(store.all()) }
    val thumbs = remember { mutableMapOf<String, Bitmap?>() }
    fun thumb(id: String) = thumbs.getOrPut(id) { store.photo(id)?.let { Bitmap.createScaledBitmap(it, 128, 128, true) } }

    var tab by remember { mutableStateOf(Tab.HOME) }
    var page by remember { mutableStateOf<Page>(Page.Tabs) }
    var patient by remember { mutableStateOf(Patient()) }
    var stage by remember { mutableStateOf<String?>(null) }
    var working by remember { mutableStateOf<Bitmap?>(null) }
    var example by remember { mutableStateOf<Bitmap?>(null) }
    var benchMs by remember { mutableStateOf<Long?>(null) }
    var benchmarking by remember { mutableStateOf(false) }
    // photos of the current eye accepted so far, and whether the grey-zone retake was already used
    val eyePhotos = remember { mutableListOf<Screening.Graded>() }
    var photoNo by remember { mutableStateOf(1) }
    var greyRetried by remember { mutableStateOf(false) }
    fun newEye() { eyePhotos.clear(); photoNo = 1; greyRetried = false }
    LaunchedEffect(Unit) { example = withContext(Dispatchers.Default) { sampleSquare(context) } }

    fun analyse(load: () -> Bitmap?) {
        page = Page.Working
        stage = STAGES.first()
        scope.launch {
            val next = withContext(Dispatchers.Default) {
                runCatching {
                    val bmp = load() ?: error("Could not read the photo")
                    working = Bitmap.createScaledBitmap(bmp, 320, (320f * bmp.height / bmp.width).toInt(), true)
                    val pl = pipeline.getOrThrow()
                    when (val r = pl.screen(bmp.toRgb()) { s -> main.post { stage = s } }) {
                        is Screening.Retake -> Page.Retake(r.reason)
                        is Screening.Graded -> {
                            eyePhotos += r
                            if (eyePhotos.size < pl.photosPerEye) {
                                main.post { photoNo = eyePhotos.size + 1 }
                                Page.Camera
                            } else {
                                val e = pl.fuseEye(eyePhotos.toList())
                                eyePhotos.clear()
                                main.post { photoNo = 1 }
                                if (e.decision == Decision.BORDERLINE && !greyRetried) {
                                    main.post { greyRetried = true }
                                    Page.Retake("retake_borderline")
                                } else {
                                    main.post { greyRetried = false }
                                    val rec = store.save(patient, e, e.square.toBitmap(), overlay(e.square, e.cam, e.camSize))
                                    Page.Result(rec, fresh = true)
                                }
                            }
                        }
                    }
                }.getOrElse { Page.Failed(it.message ?: it.toString()) }
            }
            records = store.all()
            page = next
        }
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) analyse { decodeUri(context, uri) }
    }
    fun pickPhoto() = picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))

    BackHandler(enabled = page != Page.Tabs || tab != Tab.HOME) {
        page = when (page) {
            Page.Tabs -> { tab = Tab.HOME; Page.Tabs }
            Page.Camera -> Page.New
            Page.Working -> page
            else -> Page.Tabs
        }
    }

    val c = Ad.colors
    val p = page
    if (p == Page.Camera) {
        val n = pipeline.getOrNull()?.photosPerEye ?: 1
        CameraScreen(patient.eye, if (n > 1) Texts["photo_n"].format(photoNo, n) else null,
            onCaptured = { bmp -> analyse { bmp } }, onClose = { page = Page.New })
        return
    }
    Column(Modifier.fillMaxSize().background(c.ground)) {
        Box(Modifier.weight(1f).fillMaxWidth().statusBarsPadding()) {
            when (p) {
                Page.Tabs -> when (tab) {
                    Tab.HOME -> HomeScreen(lang, onLang, pipeline.isSuccess, pipeline.exceptionOrNull()?.message, records, ::thumb,
                        onStart = { patient = Patient(eye = patient.eye); newEye(); page = Page.New },
                        onOpen = { page = Page.Result(it, fresh = false) }, onHistory = { tab = Tab.HISTORY },
                        onLearn = { tab = Tab.LEARN })
                    Tab.HISTORY -> HistoryScreen(records, ::thumb) { page = Page.Result(it, fresh = false) }
                    Tab.LEARN -> LearnScreen(null)
                    Tab.SETTINGS -> SettingsScreen(lang, onLang, modelFacts(context, pipeline.getOrNull()), benchMs, benchmarking,
                        onBenchmark = {
                            benchmarking = true
                            scope.launch {
                                benchMs = withContext(Dispatchers.Default) {
                                    runCatching { Benchmark.run(context, pipeline.getOrThrow()).getLong("median_total_ms") }.getOrNull()
                                }
                                benchmarking = false
                            }
                        },
                        onClear = { store.clear(); thumbs.clear(); records = store.all() },
                        version = context.packageManager.getPackageInfo(context.packageName, 0).versionName ?: "")
                }
                Page.New -> NewScreeningScreen(patient, example ?: sampleBlank(), { patient = it }, onBack = { page = Page.Tabs },
                    onCamera = { page = Page.Camera }, onGallery = ::pickPhoto)
                Page.Working -> ProcessingScreen(working, STAGES, stage)
                is Page.Result -> {
                    val pl = pipeline.getOrNull()
                    ResultScreen(p.rec, store.photo(p.rec.id), store.heat(p.rec.id), pl!!.grades, pl.greyHi,
                        onBack = { page = Page.Tabs },
                        onOtherEye = if (p.fresh) ({
                            patient = p.rec.patient.copy(eye = if (p.rec.patient.eye == Eye.RIGHT) Eye.LEFT else Eye.RIGHT)
                            newEye()
                            page = Page.New
                        }) else null,
                        onDone = { page = Page.Tabs; tab = Tab.HOME },
                        onDelete = if (!p.fresh) ({ store.delete(p.rec.id); thumbs.remove(p.rec.id); records = store.all(); page = Page.Tabs }) else null)
                }
                is Page.Retake -> {
                    val good = example ?: sampleBlank()
                    RetakeScreen(p.reason, good, remember(p.reason, good) { badExample(good, p.reason) },
                        onRetake = { page = Page.Camera }, onGallery = ::pickPhoto, onBack = { page = Page.Tabs })
                }
                Page.Learn -> LearnScreen(onBack = { page = Page.Tabs })
                is Page.Failed -> Column(Modifier.padding(16.dp)) {
                    TopBar(Texts["error"], { page = Page.Tabs })
                    Text(p.message, style = MaterialTheme.typography.bodyMedium, color = c.ink, modifier = Modifier.padding(16.dp))
                    PrimaryButton(Texts["back"], { page = Page.Tabs })
                }
                Page.Camera -> Unit
            }
        }
        if (p != Page.Working) SafetyBanner(onHowItWorks = if (p == Page.Learn || (p == Page.Tabs && tab == Tab.LEARN)) null else ({ page = Page.Learn }))
        if (p == Page.Tabs) BottomBar(tab) { tab = it } else Box(Modifier.navigationBarsPadding())
    }
}

private fun sampleBlank(): Bitmap = Bitmap.createBitmap(8, 8, Bitmap.Config.ARGB_8888)

/** What the Settings page says about the models, read from the app's own assets and config. */
private fun modelFacts(context: android.content.Context, p: Pipeline?): List<Pair<String, String>> {
    fun mb(name: String) = runCatching { "%.2f MB".format(context.assets.openFd(name).length / 1e6) }.getOrDefault("–")
    val cfg = runCatching { org.json.JSONObject(context.assets.open("app_config.json").bufferedReader().readText()) }.getOrNull()
    return listOf(
        "Grader (MobileNetV3-Small, INT8)" to mb("dr_int8.onnx"),
        "FDA + normalisation" to mb("preprocess.onnx"),
        "Quality model (EfficientNet-B0)" to mb("gradability.onnx"),
        "Grad-CAM++" to mb("explain.onnx"),
        "Photos per eye (each + mirror image)" to (p?.photosPerEye?.toString() ?: "–"),
        "Refer when eye P(grade ≥ 2) ≥" to (p?.greyHi?.let { "%.3f".format(it) } ?: "–"),
        "Retake once when eye P(grade ≥ 2) ≥" to (p?.let { if (it.greyLo < it.greyHi) "%.3f".format(it.greyLo) else "off" } ?: "–"),
        "FDA β" to (cfg?.optDouble("fda_beta")?.toString() ?: "–"),
        "Runtime" to "ONNX Runtime 1.31.1, CPU",
    )
}
