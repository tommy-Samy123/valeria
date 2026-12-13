# Running the fine-tuned model on a phone

The app runs Valeria's fine-tuned Gemma 4 E2B triage model (`model.litertlm`, about 3 GB) with the
[LiteRT-LM Android engine](https://ai.google.dev/edge/litert-lm/android). The model reads the user's words
and/or a photo and returns only a JSON label (category, red flags, clarifying question). Everything Valeria
says about treatment comes from the app's own protocol cards in `FirstAidResponse.kt`, never from the model.

The model is too big to go inside the APK, so it is copied onto the phone separately.

## Testing on your own phone (adb)

You need: Android Studio (it brings the JDK, the Android SDK and `adb`), the phone with
**Developer options → USB debugging** turned on, and `model.litertlm` from Drive (`valeria_runs/mix_r16/litert/`).

```bash
# 0. Use the adb that Android Studio installed (add this line to ~/.zshrc to keep it)
export PATH="$HOME/Library/Android/sdk/platform-tools:$PATH"
adb devices            # the phone should be listed as "device" (accept the prompt on the phone)

# 1. Get the code
cd ~/workspace/Samarth_Projects/valeria
git fetch origin
git checkout feat/litertlm-triage-model
git pull

# 2. Build and install the app (or open the project in Android Studio and press Run)
./gradlew installDebug

# 3. Copy the model onto the phone (1 to 3 minutes over USB)
adb shell mkdir -p /sdcard/Android/data/com.valeria.app/files
adb push ~/Downloads/model.litertlm /sdcard/Android/data/com.valeria.app/files/model.litertlm

# 4. Open the app; the top bar should say "Gemma 4 triage · on-device".
#    Watch what the model does:
adb logcat -s TriageModelEngine
```

- The first question loads the model, which takes 10 to 30 seconds. Later questions are faster.
- Re-installing with `./gradlew installDebug` keeps the model. **Uninstalling the app deletes it**, so push it again after an uninstall.
- Under each reply a small grey line says whether the model or the rules answered and which red flags fired.
- To try photos without a camera, tap the **sample photos** button (right of the mic). The photo button (left of the mic) opens your gallery.
- If the model file is missing, the app says so in the top bar and answers with the built-in rules.

The app also looks for the model in its private files folder and in `/data/local/tmp/llm/model.litertlm`.

## Getting the model to real users (not done yet)

`adb push` is fine for development and demos. For anyone else, the recommended route is a **first-run download**:
on first launch the app offers to download `model.litertlm` (Wi-Fi only, about 3 GB) from a host we control
(a Hugging Face repo or a Cloud Storage bucket), with resume support and a SHA-256 check, into the app's private
files folder. Until it finishes, the built-in rules answer. Play Asset Delivery is the other option, but its
per-pack size limits make a single 3 GB file awkward.
