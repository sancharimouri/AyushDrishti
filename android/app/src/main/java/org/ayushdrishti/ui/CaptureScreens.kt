package org.ayushdrishti.ui

import android.graphics.Bitmap
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.view.CameraController
import androidx.camera.view.LifecycleCameraController
import androidx.camera.view.PreviewView
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.compose.ui.platform.LocalLifecycleOwner
import org.ayushdrishti.Eye
import org.ayushdrishti.Patient
import org.ayushdrishti.Texts
import org.ayushdrishti.upright
import java.util.concurrent.Executors

/** Who is being screened and which eye, then camera or gallery. */
@Composable
fun NewScreeningScreen(patient: Patient, example: Bitmap, onChange: (Patient) -> Unit, onBack: () -> Unit,
                       onCamera: () -> Unit, onGallery: () -> Unit) {
    val c = Ad.colors
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        TopBar(Texts["new_title"], onBack, Texts["new_intro"])
        Column(Modifier.padding(ScreenPadding), verticalArrangement = Arrangement.spacedBy(16.dp)) {
            AdCardColumn {
                OutlinedTextField(patient.name, { onChange(patient.copy(name = it)) }, singleLine = true,
                    label = { Text("${Texts["patient_name"]} (${Texts["optional"]})") }, shape = ButtonShape,
                    modifier = Modifier.fillMaxWidth())
                OutlinedTextField(patient.age, { v -> onChange(patient.copy(age = v.filter { it.isDigit() }.take(3))) }, singleLine = true,
                    label = { Text("${Texts["patient_age"]} (${Texts["optional"]})") }, shape = ButtonShape,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number), modifier = Modifier.width(180.dp))
                Text(Texts["which_eye"], style = MaterialTheme.typography.titleSmall, color = c.ink)
                ChoiceChips(listOf(Eye.RIGHT to Texts["right_eye"], Eye.LEFT to Texts["left_eye"]), patient.eye) {
                    onChange(patient.copy(eye = it))
                }
                Text("${Texts["diabetes_for"]} (${Texts["optional"]})", style = MaterialTheme.typography.titleSmall, color = c.ink)
                ChoiceChips(listOf("lt5" to Texts["dy_lt5"], "5_10" to Texts["dy_5_10"], "gt10" to Texts["dy_gt10"],
                                   "unknown" to Texts["dy_unknown"]), patient.diabetesYears.ifBlank { null }) {
                    onChange(patient.copy(diabetesYears = it))
                }
            }
            AdCardColumn {
                Text(Texts["like_this"], style = MaterialTheme.typography.titleSmall, color = c.ink)
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Image(example.asImageBitmap(), null, modifier = Modifier.size(112.dp).clip(CircleShape))
                    Spacer(Modifier.width(14.dp))
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf("tip1", "tip2", "tip3").forEachIndexed { i, k ->
                            Row {
                                Box(Modifier.size(20.dp).clip(CircleShape).background(c.primaryTint), contentAlignment = Alignment.Center) {
                                    Text("${i + 1}", style = MaterialTheme.typography.labelSmall, color = c.primary)
                                }
                                Spacer(Modifier.width(8.dp))
                                Text(Texts[k], style = MaterialTheme.typography.bodySmall, color = c.ink)
                            }
                        }
                    }
                }
            }
            PrimaryButton(Texts["take_photo"], onCamera, icon = AdIcons.Camera)
            SecondaryButton(Texts["choose_photo"], onGallery, icon = AdIcons.Image)
            Spacer(Modifier.height(8.dp))
        }
    }
}

/** Live camera with a circle guide, torch for the clip-on lens, and a large shutter. */
@Composable
fun CameraScreen(eye: Eye, hint: String?, onCaptured: (Bitmap) -> Unit, onClose: () -> Unit) {
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    val executor = remember { Executors.newSingleThreadExecutor() }
    var granted by remember {
        mutableStateOf(ContextCompat.checkSelfPermission(context, android.Manifest.permission.CAMERA) ==
            android.content.pm.PackageManager.PERMISSION_GRANTED)
    }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted = it }
    if (!granted) {
        Column(Modifier.fillMaxSize().padding(24.dp), verticalArrangement = Arrangement.spacedBy(14.dp, Alignment.CenterVertically)) {
            Icon(AdIcons.Camera, null, tint = Ad.colors.primary, modifier = Modifier.size(48.dp))
            Text(Texts["camera_needed"], style = MaterialTheme.typography.titleMedium, color = Ad.colors.ink)
            PrimaryButton(Texts["allow_camera"], { ask.launch(android.Manifest.permission.CAMERA) })
            SecondaryButton(Texts["back"], onClose)
        }
        return
    }
    val controller = remember { LifecycleCameraController(context).apply { setEnabledUseCases(CameraController.IMAGE_CAPTURE) } }
    DisposableEffect(owner) {
        controller.bindToLifecycle(owner)
        onDispose { controller.enableTorch(false); controller.unbind(); executor.shutdown() }
    }
    var busy by remember { mutableStateOf(false) }
    var torch by remember { mutableStateOf(false) }
    Box(Modifier.fillMaxSize().background(Color.Black)) {
        AndroidView(factory = { PreviewView(it).apply { this.controller = controller } }, modifier = Modifier.fillMaxSize())
        Canvas(Modifier.fillMaxSize()) {
            val r = size.width * 0.42f
            val centre = Offset(size.width / 2, size.height * 0.45f)
            val circle = Path().apply { addOval(Rect(centre, r)) }
            val outside = Path().apply { fillType = PathFillType.EvenOdd; addRect(Rect(Offset.Zero, size)); addPath(circle) }
            drawPath(outside, Color.Black.copy(alpha = 0.6f))
            drawCircle(Color.White, r, centre, style = Stroke(width = 3.dp.toPx()))
        }
        // top: close, eye label, torch
        Row(Modifier.fillMaxWidth().statusBarsPadding().padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = onClose, modifier = Modifier.background(Color.Black.copy(alpha = 0.4f), CircleShape)) {
                Icon(AdIcons.Close, Texts["close"], tint = Color.White)
            }
            Spacer(Modifier.weight(1f))
            Text(Texts[if (eye == Eye.RIGHT) "right_eye" else "left_eye"], color = Color.White, style = MaterialTheme.typography.titleMedium,
                 modifier = Modifier.background(Color.Black.copy(alpha = 0.4f), PillShape).padding(horizontal = 14.dp, vertical = 6.dp))
            Spacer(Modifier.weight(1f))
            IconButton(onClick = { torch = !torch; controller.enableTorch(torch) },
                       modifier = Modifier.background(if (torch) Color(0xFFF2B233) else Color.Black.copy(alpha = 0.4f), CircleShape)) {
                Icon(AdIcons.Flash, Texts["torch"], tint = if (torch) Color(0xFF13241F) else Color.White)
            }
        }
        Column(Modifier.align(Alignment.BottomCenter).fillMaxWidth().navigationBarsPadding().padding(bottom = 28.dp),
               horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(18.dp)) {
            if (hint != null) Text(hint, color = Color.White, style = MaterialTheme.typography.titleMedium,
                 modifier = Modifier.background(Color.Black.copy(alpha = 0.45f), PillShape).padding(horizontal = 16.dp, vertical = 8.dp))
            Text(Texts["fill_circle"], color = Color.White, style = MaterialTheme.typography.bodyLarge,
                 modifier = Modifier.background(Color.Black.copy(alpha = 0.45f), PillShape).padding(horizontal = 16.dp, vertical = 8.dp))
            Box(Modifier.size(78.dp).border(4.dp, Color.White, CircleShape).padding(7.dp).clip(CircleShape)
                    .background(if (busy) Color.Gray else Color.White)
                    .clickable(enabled = !busy) {
                        busy = true
                        controller.takePicture(executor, object : ImageCapture.OnImageCapturedCallback() {
                            override fun onCaptureSuccess(image: ImageProxy) {
                                val bmp = image.use { it.upright() }
                                ContextCompat.getMainExecutor(context).execute { busy = false; onCaptured(bmp) }
                            }
                            override fun onError(exception: ImageCaptureException) {
                                ContextCompat.getMainExecutor(context).execute { busy = false }
                            }
                        })
                    })
        }
    }
}

/** The pipeline's six stages, ticked off live as the phone runs them. */
@Composable
fun ProcessingScreen(photo: Bitmap?, stages: List<String>, current: String?) {
    val c = Ad.colors
    val pulse by rememberInfiniteTransition(label = "pulse").animateFloat(0.55f, 1f,
        infiniteRepeatable(tween(700), RepeatMode.Reverse), label = "a")
    Column(Modifier.fillMaxSize().padding(ScreenPadding), horizontalAlignment = Alignment.CenterHorizontally,
           verticalArrangement = Arrangement.Center) {
        Box(Modifier.size(170.dp).clip(CircleShape).background(Color.Black).alpha(pulse), contentAlignment = Alignment.Center) {
            if (photo != null) Image(photo.asImageBitmap(), null, modifier = Modifier.fillMaxSize(),
                                     contentScale = androidx.compose.ui.layout.ContentScale.Crop)
        }
        Spacer(Modifier.height(20.dp))
        Text(Texts["working_title"], style = MaterialTheme.typography.headlineSmall, color = c.ink)
        Text(Texts["working_sub"], style = MaterialTheme.typography.bodyMedium, color = c.inkMuted)
        Spacer(Modifier.height(20.dp))
        val idx = stages.indexOf(current)
        Column(Modifier.fillMaxWidth().adCard().padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            stages.forEachIndexed { i, s ->
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(24.dp), contentAlignment = Alignment.Center) {
                        when {
                            i < idx -> Box(Modifier.size(22.dp).clip(CircleShape).background(c.primary), contentAlignment = Alignment.Center) {
                                Icon(AdIcons.Check, null, tint = c.onPrimary, modifier = Modifier.size(14.dp))
                            }
                            i == idx -> CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.5.dp, color = c.primary)
                            else -> Box(Modifier.size(20.dp).border(2.dp, c.outlineStrong, CircleShape))
                        }
                    }
                    Spacer(Modifier.width(12.dp))
                    Text(Texts["step_$s"], style = MaterialTheme.typography.bodyLarge, color = if (i <= idx) c.ink else c.inkMuted)
                }
            }
        }
    }
}
