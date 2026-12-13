package com.valeria.app

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Collections
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.MicOff
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Send
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FloatingActionButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import com.valeria.app.llm.TriageModelEngine
import com.valeria.app.settings.AppSettingsRepository
import com.valeria.app.speech.SpeechToTextHelper
import com.valeria.app.speech.TextToSpeechHelper
import com.valeria.app.triage.TriageResponder
import com.valeria.app.triage.TriageResult
import com.valeria.app.ui.ConversationBubble
import com.valeria.app.ui.ValeriaTheme
import com.valeria.app.ui.settings.SettingsScreen
import kotlinx.coroutines.delay
import java.io.File

private const val ROUTE_HOME = "home"
private const val ROUTE_SETTINGS = "settings"
private const val SAMPLES_DIR = "samples"

class MainActivity : ComponentActivity() {

    private var micPermissionGranted by mutableStateOf(false)

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { permissions ->
        micPermissionGranted = permissions[Manifest.permission.RECORD_AUDIO] == true
        if (!micPermissionGranted) {
            Toast.makeText(this, "Microphone permission is required for voice commands", Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        micPermissionGranted = ContextCompat.checkSelfPermission(
            this, Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED

        setContent {
            ValeriaTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background
                ) {
                    ValeriaRoot(
                        hasMicPermission = micPermissionGranted,
                        onRequestPermission = {
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                                permissionLauncher.launch(
                                    arrayOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS)
                                )
                            } else {
                                permissionLauncher.launch(arrayOf(Manifest.permission.RECORD_AUDIO))
                            }
                        }
                    )
                }
            }
        }
    }
}

@Composable
fun ValeriaRoot(
    hasMicPermission: Boolean,
    onRequestPermission: () -> Unit
) {
    val context = LocalContext.current
    val appContext = context.applicationContext
    val navController = rememberNavController()
    val settingsRepo = remember { AppSettingsRepository(appContext) }
    val modelEngine = remember { TriageModelEngine(appContext) }
    val mainHandler = remember { Handler(Looper.getMainLooper()) }
    val useHardcodedRules by settingsRepo.useHardcodedRules.collectAsStateWithLifecycle(initialValue = false)

    DisposableEffect(Unit) {
        onDispose { modelEngine.shutdown() }
    }

    LaunchedEffect(useHardcodedRules) {
        if (useHardcodedRules) {
            modelEngine.close()
        } else if (modelEngine.isModelAvailable()) {
            // Loading a 3 GB model takes several seconds; start now so the first question is fast.
            modelEngine.preloadAsync()
        }
    }

    NavHost(navController = navController, startDestination = ROUTE_HOME) {
        composable(ROUTE_HOME) {
            ValeriaScreen(
                hasMicPermission = hasMicPermission,
                onRequestPermission = onRequestPermission,
                useHardcodedRules = useHardcodedRules,
                modelEngine = modelEngine,
                mainHandler = mainHandler,
                onOpenSettings = { navController.navigate(ROUTE_SETTINGS) }
            )
        }
        composable(ROUTE_SETTINGS) {
            SettingsScreen(
                repository = settingsRepo,
                useHardcodedRules = useHardcodedRules,
                onBack = { navController.popBackStack() }
            )
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ValeriaScreen(
    hasMicPermission: Boolean,
    onRequestPermission: () -> Unit,
    useHardcodedRules: Boolean,
    modelEngine: TriageModelEngine,
    mainHandler: Handler,
    onOpenSettings: () -> Unit,
    viewModel: ValeriaViewModel = androidx.lifecycle.viewmodel.compose.viewModel()
) {
    val context = LocalContext.current
    val messages = viewModel.messages
    var isMuted by remember { mutableStateOf(true) }
    var isListening by remember { mutableStateOf(false) }
    var isSpeaking by remember { mutableStateOf(false) }
    var isGenerating by remember { mutableStateOf(false) }
    var isTtsPaused by remember { mutableStateOf(false) }
    var currentTtsText by remember { mutableStateOf("") }
    var typed by remember { mutableStateOf("") }
    var showSamples by remember { mutableStateOf(false) }
    val scrollState = rememberScrollState()

    val ttsHelperState = remember { mutableStateOf<TextToSpeechHelper?>(null) }
    val useHardcodedNow by rememberUpdatedState(useHardcodedRules)

    fun speak(text: String) {
        if (text.isBlank()) return
        currentTtsText = text
        ttsHelperState.value?.speak(text)
        isSpeaking = true
    }

    fun showReply(index: Int, reply: TriageResponder.Reply) {
        val debug = buildString {
            append(if (reply.source == "model") "model" else reply.source)
            if (reply.redFlags.isNotEmpty()) append(" · red flags: ").append(reply.redFlags.joinToString(", "))
        }
        if (index in messages.indices) {
            messages[index] = ConversationMessage(reply.text, fromUser = false, debug = debug)
        }
        viewModel.pendingClarifyContext = if (reply.askedClarifyingQuestion) viewModel.lastModelInput else null
        viewModel.pendingClarifyImage = if (reply.askedClarifyingQuestion) viewModel.lastImagePath else null
        speak(reply.text)
    }

    /** One user turn: words, a photo, or both. */
    fun handleInput(rawText: String, imagePath: String?) {
        val text = rawText.trim()
        if (text.isBlank() && imagePath == null) return
        if (isGenerating) return

        messages.add(
            ConversationMessage(
                text = text.ifBlank { "(photo)" },
                fromUser = true,
                imagePath = imagePath
            )
        )

        // After Valeria asked a clarifying question, read the answer together with what came before.
        val modelText = viewModel.pendingClarifyContext?.let { "$it $text".trim() } ?: text
        val modelImage = imagePath ?: viewModel.pendingClarifyImage
        viewModel.lastModelInput = modelText
        viewModel.lastImagePath = modelImage
        viewModel.pendingClarifyContext = null
        viewModel.pendingClarifyImage = null

        if (useHardcodedNow || (!modelEngine.isModelAvailable() && modelImage == null)) {
            val reply = TriageResponder.respond(modelText, model = null, hadPhoto = false)
            val note = if (!useHardcodedNow) " (model not installed, using built-in rules)" else ""
            messages.add(ConversationMessage(reply.text, fromUser = false, debug = "rules$note"))
            speak(reply.text)
            return
        }
        if (!modelEngine.isModelAvailable()) {
            messages.add(
                ConversationMessage(
                    "Photos need the on-device model, and it isn't installed yet. Tell me what happened instead.",
                    fromUser = false,
                    debug = "model missing"
                )
            )
            return
        }

        messages.add(
            ConversationMessage(
                if (modelEngine.isLoaded()) "Thinking…" else "Loading the model (first time takes a few seconds)…",
                fromUser = false
            )
        )
        val assistantIndex = messages.lastIndex
        isGenerating = true
        modelEngine.classifyAsync(modelText, modelImage, mainHandler) { res ->
            isGenerating = false
            val parsed = res.getOrNull()?.let { TriageResult.parse(it) }
            res.exceptionOrNull()?.let {
                Toast.makeText(context, "Model error: ${it.message}", Toast.LENGTH_LONG).show()
            }
            val reply = TriageResponder.respond(modelText, parsed, hadPhoto = modelImage != null)
            showReply(assistantIndex, reply)
        }
    }

    val photoPicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) {
            val path = copyUriToCache(context, uri)
            if (path != null) handleInput(typed, path).also { typed = "" }
            else Toast.makeText(context, "Couldn't open that photo", Toast.LENGTH_SHORT).show()
        }
    }

    val stt = remember(context) {
        SpeechToTextHelper(
            context.applicationContext,
            callback = { result ->
                result.onSuccess { text -> handleInput(text, null) }
                    .onFailure { error ->
                        Toast.makeText(context, error.message ?: "Speech error", Toast.LENGTH_SHORT).show()
                    }
            },
            getActivelySpeakingText = { if (isSpeaking) currentTtsText else null },
            onSpeechDetected = {
                if (isSpeaking) {
                    ttsHelperState.value?.stop()
                    isSpeaking = false
                }
            },
            onListeningEnded = { isListening = false }
        )
    }

    LaunchedEffect(isMuted, isGenerating, isListening) {
        val serviceIntent = Intent(context, MicForegroundService::class.java)
        if (!isMuted && !isGenerating && !isListening) {
            delay(300) // Brief delay to avoid overwhelming the speech recognizer
            if (!isMuted && !isGenerating) {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    context.startForegroundService(serviceIntent)
                } else {
                    context.startService(serviceIntent)
                }
                stt.startListening()
                isListening = true
            }
        } else if (isMuted && isListening) {
            serviceIntent.action = "STOP"
            context.startService(serviceIntent)
            stt.stopListening()
            isListening = false
        }
    }

    DisposableEffect(Unit) {
        val tts = TextToSpeechHelper(
            context,
            onDone = {
                isSpeaking = false
                isTtsPaused = false
            }
        )
        tts.init()
        ttsHelperState.value = tts
        onDispose {
            stt.release()
            tts.release()
            ttsHelperState.value = null
            val stopIntent = Intent(context, MicForegroundService::class.java).apply { action = "STOP" }
            context.startService(stopIntent)
        }
    }

    LaunchedEffect(messages.size) {
        if (messages.isNotEmpty()) scrollState.animateScrollTo(scrollState.maxValue)
    }

    if (showSamples) {
        SamplePhotoDialog(
            onPick = { assetName ->
                showSamples = false
                val path = copySampleToCache(context, assetName)
                if (path != null) {
                    handleInput(typed, path)
                    typed = ""
                } else {
                    Toast.makeText(context, "Couldn't open that sample photo", Toast.LENGTH_SHORT).show()
                }
            },
            onDismiss = { showSamples = false }
        )
    }

    val modeLabel = when {
        useHardcodedRules -> "Built-in rules"
        modelEngine.isModelAvailable() -> "Gemma 4 triage · on-device" +
            (modelEngine.loadedBackend?.let { " · $it" } ?: "")
        else -> "Model not installed · using built-in rules"
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("Valeria", color = Color.White)
                        Text(modeLabel, style = MaterialTheme.typography.labelSmall, color = Color.Gray)
                    }
                },
                actions = {
                    IconButton(onClick = onOpenSettings) {
                        Icon(Icons.Default.Settings, contentDescription = "Settings", tint = Color.White)
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.surface,
                    titleContentColor = Color.White
                )
            )
        },
        containerColor = MaterialTheme.colorScheme.background
    ) { padding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(MaterialTheme.colorScheme.background)
                .padding(padding)
        ) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(horizontal = 24.dp, vertical = 16.dp)
            ) {
                Text(
                    text = "First-aid assistant · Works offline",
                    style = MaterialTheme.typography.bodySmall,
                    color = Color.Gray,
                    modifier = Modifier.fillMaxWidth(),
                    textAlign = TextAlign.Center
                )
                Spacer(modifier = Modifier.height(12.dp))

                if (!hasMicPermission) {
                    Text(
                        text = "Microphone access is needed so Valeria can hear you. Tap the mic to allow.",
                        color = Color.White.copy(alpha = 0.8f),
                        modifier = Modifier.padding(vertical = 8.dp),
                        textAlign = TextAlign.Center
                    )
                }

                Column(
                    modifier = Modifier
                        .weight(1f)
                        .verticalScroll(scrollState),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    if (messages.isEmpty()) {
                        Text(
                            text = "Say \"Valeria, I cut my hand\", type what happened, or send a photo of the injury.",
                            color = Color.White.copy(alpha = 0.6f),
                            style = MaterialTheme.typography.bodyMedium,
                            modifier = Modifier
                                .padding(vertical = 24.dp)
                                .fillMaxWidth(),
                            textAlign = TextAlign.Center
                        )
                    } else {
                        messages.forEach { msg ->
                            Column(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalAlignment = if (msg.fromUser) Alignment.End else Alignment.Start
                            ) {
                                msg.imagePath?.let { PhotoThumb(it) }
                                ConversationBubble(text = msg.text, fromUser = msg.fromUser)
                                msg.debug?.let {
                                    Text(it, style = MaterialTheme.typography.labelSmall, color = Color.Gray)
                                }
                            }
                        }
                    }
                }

                Spacer(modifier = Modifier.height(8.dp))

                Row(verticalAlignment = Alignment.CenterVertically) {
                    OutlinedTextField(
                        value = typed,
                        onValueChange = { typed = it },
                        placeholder = { Text("Type what happened") },
                        singleLine = true,
                        modifier = Modifier.weight(1f)
                    )
                    IconButton(
                        enabled = typed.isNotBlank() && !isGenerating,
                        onClick = { handleInput(typed, null); typed = "" }
                    ) {
                        Icon(Icons.Default.Send, contentDescription = "Send", tint = Color.White)
                    }
                }

                Spacer(modifier = Modifier.height(12.dp))

                Box(modifier = Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
                    if (isSpeaking || isTtsPaused) {
                        Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                            FloatingActionButton(
                                onClick = {
                                    if (isTtsPaused) {
                                        ttsHelperState.value?.resume()
                                        isTtsPaused = false
                                        isSpeaking = true
                                    } else {
                                        ttsHelperState.value?.pause()
                                        isTtsPaused = true
                                        isSpeaking = false
                                    }
                                },
                                containerColor = MaterialTheme.colorScheme.primary,
                                contentColor = Color.Black,
                                modifier = Modifier.size(72.dp)
                            ) {
                                Icon(
                                    imageVector = if (isTtsPaused) Icons.Default.PlayArrow else Icons.Default.Pause,
                                    contentDescription = if (isTtsPaused) "Play" else "Pause",
                                    modifier = Modifier.size(32.dp)
                                )
                            }
                            FloatingActionButton(
                                onClick = {
                                    ttsHelperState.value?.stop()
                                    isSpeaking = false
                                    isTtsPaused = false
                                    currentTtsText = ""
                                },
                                containerColor = Color.Red,
                                contentColor = Color.White,
                                modifier = Modifier.size(72.dp)
                            ) {
                                Icon(Icons.Default.Stop, contentDescription = "Stop", modifier = Modifier.size(32.dp))
                            }
                        }
                    } else {
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(20.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            IconButton(
                                enabled = !isGenerating,
                                onClick = {
                                    photoPicker.launch(
                                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                    )
                                }
                            ) {
                                Icon(Icons.Default.PhotoLibrary, contentDescription = "Send a photo", tint = Color.White)
                            }
                            FloatingActionButton(
                                onClick = {
                                    if (!hasMicPermission) {
                                        onRequestPermission()
                                        return@FloatingActionButton
                                    }
                                    isMuted = !isMuted // Toggle continuous listening
                                },
                                containerColor = if (isMuted) MaterialTheme.colorScheme.surface else MaterialTheme.colorScheme.primary,
                                contentColor = if (isMuted) Color.White else Color.Black,
                                modifier = Modifier.size(72.dp)
                            ) {
                                Icon(
                                    imageVector = if (isMuted) Icons.Default.MicOff else Icons.Default.Mic,
                                    contentDescription = if (isMuted) "Unmute mic" else "Mute mic",
                                    modifier = Modifier.size(32.dp)
                                )
                            }
                            IconButton(enabled = !isGenerating, onClick = { showSamples = true }) {
                                Icon(Icons.Default.Collections, contentDescription = "Try a sample photo", tint = Color.White)
                            }
                        }
                    }
                }
            }
        }
    }
}

/** Lists the bundled photos in assets/samples (one per injury type) so the model can be tried without a camera. */
@Composable
private fun SamplePhotoDialog(onPick: (String) -> Unit, onDismiss: () -> Unit) {
    val context = LocalContext.current
    val names = remember {
        (context.assets.list(SAMPLES_DIR) ?: emptyArray())
            .filter { it.endsWith(".jpg", true) || it.endsWith(".jpeg", true) || it.endsWith(".png", true) }
            .sorted()
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Try a sample photo") },
        text = {
            Column(
                modifier = Modifier.verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                if (names.isEmpty()) Text("No sample photos are bundled in this build.")
                names.forEach { name ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { onPick(name) }
                            .padding(4.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        val bmp = remember(name) {
                            // A thumbnail that fails to decode just shows no picture; it must not crash the dialog.
                            try {
                                context.assets.open("$SAMPLES_DIR/$name").use {
                                    BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = 8 })
                                }
                            } catch (t: Throwable) {
                                null
                            }
                        }
                        bmp?.let {
                            Image(
                                bitmap = it.asImageBitmap(),
                                contentDescription = null,
                                contentScale = ContentScale.Crop,
                                modifier = Modifier
                                    .size(56.dp)
                                    .clip(RoundedCornerShape(8.dp))
                            )
                        }
                        Spacer(Modifier.width(12.dp))
                        Text(sampleLabel(name))
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("Close") } }
    )
}

@Composable
private fun PhotoThumb(path: String) {
    val bmp = remember(path) {
        try {
            BitmapFactory.decodeFile(path, BitmapFactory.Options().apply { inSampleSize = 4 })
        } catch (t: Throwable) {
            null
        }
    }
    bmp?.let {
        Image(
            bitmap = it.asImageBitmap(),
            contentDescription = "Photo you sent",
            contentScale = ContentScale.Crop,
            modifier = Modifier
                .size(140.dp)
                .clip(RoundedCornerShape(12.dp))
                .padding(bottom = 4.dp)
        )
    }
}

/** "laceration_1.jpg" -> "Laceration 1" */
private fun sampleLabel(fileName: String): String =
    fileName.substringBeforeLast('.').replace('_', ' ').replace('-', ' ')
        .replaceFirstChar { it.uppercase() }

/** The model reads photos from a file path, so samples and picked photos are copied into the cache first. */
private fun copySampleToCache(context: Context, assetName: String): String? = try {
    val out = File(File(context.cacheDir, "photos").apply { mkdirs() }, "sample_$assetName")
    if (!out.exists()) {
        context.assets.open("$SAMPLES_DIR/$assetName").use { input -> out.outputStream().use { input.copyTo(it) } }
    }
    out.absolutePath
} catch (e: Exception) {
    null
}

private fun copyUriToCache(context: Context, uri: Uri): String? = try {
    val out = File(File(context.cacheDir, "photos").apply { mkdirs() }, "picked_${System.currentTimeMillis()}.jpg")
    context.contentResolver.openInputStream(uri)?.use { input -> out.outputStream().use { input.copyTo(it) } }
    out.takeIf { it.length() > 0 }?.absolutePath
} catch (e: Exception) {
    null
}

class ValeriaViewModel : androidx.lifecycle.ViewModel() {
    val messages = androidx.compose.runtime.mutableStateListOf<ConversationMessage>()

    /** What the user said before Valeria asked a clarifying question; prepended to their answer. */
    var pendingClarifyContext: String? = null
    var lastModelInput: String? = null
    var pendingClarifyImage: String? = null
    var lastImagePath: String? = null
}

data class ConversationMessage(
    val text: String,
    val fromUser: Boolean,
    val imagePath: String? = null,
    /** Small grey line under a reply: which path answered and which red flags fired. */
    val debug: String? = null
)
