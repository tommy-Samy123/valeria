package com.valeria.app.llm

import android.content.Context
import android.os.Handler
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.SamplerConfig
import java.io.File
import java.util.concurrent.Executors

/**
 * Runs the fine-tuned Gemma 4 E2B triage model (model.litertlm, about 3 GB) with the LiteRT-LM Android engine.
 *
 * The model is too big for the APK, so it is looked up on the phone (first match wins):
 *   1. /sdcard/Android/data/com.valeria.app/files/model.litertlm   (adb push, see MODEL_ON_PHONE.md)
 *   2. the app's private files dir                                   (future first-run download)
 *   3. /data/local/tmp/llm/model.litertlm                           (developer fallback)
 *
 * Every request uses a fresh conversation with the exact training system prompt and greedy decoding,
 * because the app needs the same label each time, not creative text.
 */
class TriageModelEngine(private val context: Context) {

    private val executor = Executors.newSingleThreadExecutor()
    private var engine: Engine? = null

    /** False after the vision encoder failed to load; photos then fall back to asking for words. */
    @Volatile
    var supportsImages: Boolean = true
        private set

    @Volatile
    var loadedBackend: String? = null
        private set

    fun candidateFiles(): List<File> = listOfNotNull(
        context.getExternalFilesDir(null)?.let { File(it, MODEL_FILE_NAME) },
        File(context.filesDir, MODEL_FILE_NAME),
        File("/data/local/tmp/llm", MODEL_FILE_NAME)
    )

    fun findModelFile(): File? = candidateFiles().firstOrNull { it.isFile && it.canRead() && it.length() > 0L }

    fun isModelAvailable(): Boolean = findModelFile() != null

    fun isLoaded(): Boolean = engine != null

    /**
     * Loads the model if needed. Tries GPU, then CPU. Each tries the vision encoder first and,
     * if that fails, loads text-only so voice still works. Takes several seconds: call off the main thread.
     */
    @Synchronized
    fun loadIfNeeded(): Result<Unit> {
        if (engine != null) return Result.success(Unit)
        val file = findModelFile() ?: return Result.failure(
            IllegalStateException(
                "Model not found. Copy model.litertlm to " +
                    (context.getExternalFilesDir(null)?.absolutePath ?: "the app's files folder") +
                    " (see MODEL_ON_PHONE.md)."
            )
        )
        val attempts = listOf(
            Triple("GPU", { Backend.GPU() as Backend }, true),
            Triple("CPU", { Backend.CPU() as Backend }, true),
            Triple("GPU", { Backend.GPU() as Backend }, false),
            Triple("CPU", { Backend.CPU() as Backend }, false)
        )
        var last: Throwable? = null
        for ((name, backend, withVision) in attempts) {
            try {
                val config = EngineConfig(
                    modelPath = file.absolutePath,
                    backend = backend(),
                    visionBackend = if (withVision) Backend.GPU() else null,
                    cacheDir = context.cacheDir.path
                )
                Log.i(TAG, "Loading ${file.absolutePath} (${file.length() / 1_000_000} MB) backend=$name vision=$withVision")
                val e = Engine(config)
                e.initialize()
                engine = e
                supportsImages = withVision
                loadedBackend = name + if (withVision) "+vision" else ""
                return Result.success(Unit)
            } catch (t: Throwable) {
                Log.w(TAG, "Load failed backend=$name vision=$withVision: ${t.message}")
                last = t
            }
        }
        return Result.failure(last ?: IllegalStateException("No LiteRT-LM backend could load the model"))
    }

    /** Loads the model in the background so the first question is fast. */
    fun preloadAsync() {
        executor.execute { loadIfNeeded() }
    }

    /**
     * Runs one triage request and returns the model's raw reply (expected: one JSON object).
     * Blocking; use [classifyAsync] from the UI.
     */
    fun classify(userText: String, imagePath: String?): Result<String> {
        val load = loadIfNeeded()
        load.exceptionOrNull()?.let { return Result.failure(it) }
        val e = engine ?: return Result.failure(IllegalStateException("Model not loaded"))
        val parts = mutableListOf<Content>()
        if (imagePath != null) {
            if (!supportsImages) {
                return Result.failure(IllegalStateException("This model build could not load its photo encoder"))
            }
            parts += Content.ImageFile(imagePath)
        }
        if (userText.isNotBlank()) parts += Content.Text(userText.trim())
        if (parts.isEmpty()) return Result.failure(IllegalArgumentException("Nothing to classify"))
        return try {
            val config = ConversationConfig(
                systemInstruction = Contents.of(TriageSystemPrompt.TEXT),
                // topK = 1 is greedy decoding: the most likely token every time, so the same input
                // always gives the same label (matches how the model was evaluated).
                samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 1.0)
            )
            val reply = e.createConversation(config).use { conversation ->
                val message = conversation.sendMessage(Contents.of(*parts.toTypedArray()))
                // Join the reply's text parts (the model answers with text only).
                message.contents.contents.filterIsInstance<Content.Text>().joinToString("") { it.text }
            }
            Log.i(TAG, "Model reply: $reply")
            Result.success(reply)
        } catch (t: Throwable) {
            Log.e(TAG, "Inference failed", t)
            Result.failure(t)
        }
    }

    fun classifyAsync(
        userText: String,
        imagePath: String?,
        mainHandler: Handler,
        onResult: (Result<String>) -> Unit
    ) {
        executor.execute {
            val result = classify(userText, imagePath)
            mainHandler.post { onResult(result) }
        }
    }

    @Synchronized
    fun close() {
        try {
            engine?.close()
        } catch (_: Throwable) {
        }
        engine = null
        loadedBackend = null
    }

    fun shutdown() {
        executor.execute { close() }
        executor.shutdown()
    }

    companion object {
        const val MODEL_FILE_NAME = "model.litertlm"
        private const val TAG = "TriageModelEngine"
    }
}
