# Valeria

Voice-activated first-aid assistant for Android. Works **offline** using on-device speech and either Valeria's **fine-tuned Gemma 4 E2B triage model** (default, run with LiteRT-LM) or a **hardcoded rule-based** first-aid flow.

## Features

- **Speech-to-text**: Android `SpeechRecognizer` with `EXTRA_PREFER_OFFLINE` when available (no internet required when language pack is installed).
- **Text-to-speech**: Android `TextToSpeech` using the default system engine (offline when language data is installed).
- **Triage model (default)**: the fine-tuned Gemma 4 E2B model (`model.litertlm`, about 3 GB) runs on the phone with the [LiteRT-LM Android engine](https://ai.google.dev/edge/litert-lm/android) (`com.google.ai.edge.litertlm:litertlm-android`). It reads the user's words and/or a photo and returns only a JSON label (injury category, red flags, clarifying question). The treatment steps Valeria says come from the app's own protocol cards (`FirstAidResponse.kt`), and red-flag rules (`RedFlagRules.kt`) can escalate to an emergency.
- **Photos**: pick a photo from the gallery, or try one of the bundled sample photos (`app/src/main/assets/samples/`, one per injury type; credits in `ATTRIBUTION.md` there).
- **Hardcoded rules**: Fast keyword matching for common injuries — no model file; toggle in **Settings**. Also used automatically when the model file is missing.

## The model file

The model is too big for the APK, so it is copied onto the phone separately (`adb push` into `/sdcard/Android/data/com.valeria.app/files/model.litertlm`). Step-by-step instructions are in **[MODEL_ON_PHONE.md](MODEL_ON_PHONE.md)**.

## Requirements

- **minSdk 26** (Android 8.0)
- **targetSdk 34**
- Microphone permission (requested at runtime)
- **Model mode**: a recent phone with about 8 GB RAM or more is recommended (the model is about 3 GB); emulators are often unreliable for LLM inference.

The app loads the model with **GPU first**, then **CPU**, and falls back to text-only if the photo encoder cannot load.

For best offline behavior:

- **STT**: On Android 10+, install the desired language for on-device recognition in Settings → Google → Voice.
- **TTS**: Install offline language data for your default language in Settings → Accessibility → Text-to-speech.

## Build and run

The project uses **Android Gradle Plugin 8.13**, **Gradle 8.14.3** and **Kotlin 2.4** (LiteRT-LM is built with Kotlin 2.4 and Java 25 bytecode, which older toolchains cannot read); AGP 8.5.1+ also means native libraries (including LiteRT-LM's) are **ZIP-aligned for 16 KB page-size devices**, matching [Google’s requirement](https://developer.android.com/guide/practices/page-sizes) for Play when you target Android 15+.

1. Open the project in **Android Studio** (Hedgehog or newer recommended).
2. Sync Gradle.
3. Connect a **physical device** (recommended for the model) or an emulator (API 26+).
4. Run the **app** configuration.

From the command line:

```bash
# Windows
gradlew.bat assembleDebug

# macOS/Linux
./gradlew assembleDebug
```

Install the APK from `app/build/outputs/apk/debug/`.

## Project structure

```
app/src/main/java/com/valeria/app/
├── MainActivity.kt              # Navigation, chat, mic, photos, model vs hardcoded
├── ValeriaApp.kt
├── firstaid/
│   └── FirstAidResponse.kt      # Rule-based first-aid responses
├── llm/
│   ├── TriageModelEngine.kt     # LiteRT-LM engine: loads model.litertlm, text + photo -> JSON
│   └── TriageSystemPrompt.kt    # Exact system prompt used in training
├── settings/
│   └── AppSettingsRepository.kt # DataStore: hardcoded vs model (default model)
├── triage/
│   ├── TriageResult.kt          # Parses the model's JSON label
│   ├── RedFlagRules.kt          # Emergency red-flag keyword rules
│   └── TriageResponder.kt       # Label + red flags -> protocol card reply
├── speech/
│   ├── SpeechToTextHelper.kt
│   └── TextToSpeechHelper.kt
└── ui/
    ├── ConversationBubble.kt
    ├── ValeriaTheme.kt
    └── settings/
        └── SettingsScreen.kt
```

## Usage

1. Grant microphone permission when prompted.
2. Open **Settings** (gear) to choose the **triage model** or **Hardcoded rules**.
3. Tap the **mic** and describe the situation (e.g. *"I cut my hand"*, *"nosebleed"*), or send a photo (gallery or sample photos).
4. Valeria replies in the chat and speaks the answer.

## Disclaimer

Valeria is for **support and quick guidance**, not emergency response. In an emergency, call 911 or local emergency services. Do not substitute Valeria for professional medical care.

## Later (not in this build)

- **First-run model download** so the model doesn't need `adb push` (see MODEL_ON_PHONE.md).
