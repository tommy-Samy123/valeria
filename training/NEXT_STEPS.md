# After training: from the Drive checkpoint to the phone

Training is finished. The run to ship is **`mix_r16`** (text + photos, LoRA r16, 968 steps). Everything it produced is
in Google Drive under `MyDrive/valeria_runs`:

| Folder | What it is | Needed for |
|---|---|---|
| `mix_r16/lora/` | The final adapter (143 MB) plus processor and chat template | Merging and export |
| `mix_r16/checkpoints/checkpoint-968/` | The same adapter weights plus optimizer state | Only to continue training |
| `mix_r16/checkpoints/checkpoint-950/` | An earlier checkpoint | Nothing (can be ignored) |
| `eval_base/`, `eval_text_r16/`, `eval_mix_r16/` | Scores on the 944-example test set | Step 3 |
| `data.zip`, `requirements-lock.txt` | Exact data splits and library versions | Re-running anything in Colab |

`lora/` and `checkpoint-968/` hold identical adapter weights (`train_gemma4.py` saves `lora/` right after the last
step). Use `lora/`.

The steps below are in order. Steps 1 and 3 run on the Mac. Step 2 needs a lot of RAM and is easiest in Colab.

---

## Step 1. Download the run to the Mac (about 180 MB)

From the repo root:

```bash
training/scripts/download_run.sh                 # mix_r16/lora + eval_* + requirements-lock.txt
```

The script looks for Drive in this order. Set up whichever is easiest once:

1. **Google Drive for desktop** (recommended): install it from https://www.google.com/drive/download/, sign in,
   and the script finds `~/Library/CloudStorage/GoogleDrive-*/My Drive/valeria_runs` by itself.
2. **rclone**: `brew install rclone`, then `rclone config` → `n` (new remote) → name `gdrive` → type `drive` →
   accept the defaults and sign in in the browser.
3. **By hand**: in drive.google.com right-click `valeria_runs` → Download, unzip, then
   `VALERIA_RUNS=~/Downloads/valeria_runs training/scripts/download_run.sh`.

Options: `--checkpoint` also copies the newest checkpoint, `--data` copies and unzips `data.zip` into
`training/data/` (needed for step 4 on the Mac), `--litert` copies the exported phone model after step 2.
Everything lands in `training/outputs/`, which git ignores.

## Step 2. Merge the adapter and export a `.litertlm` for the phone

**Free Colab doesn't have enough memory for the export. Use a Colab High-RAM runtime (section 7 of the notebook), or Kaggle: follow [`KAGGLE_EXPORT.md`](KAGGLE_EXPORT.md).**

The phone runs one file (about 2.6 GB). Making it takes two commands:

```bash
# 2a. Merge the LoRA adapter into the 16-bit base model (~10 GB folder)
python training/scripts/merge_lora.py --adapter <runs>/mix_r16/lora --out training/outputs/mix_r16/merged

# 2b. Convert to LiteRT-LM and run two test prompts
training/scripts/export_litertlm.sh training/outputs/mix_r16/merged training/outputs/mix_r16/litert
```

**Easiest: run it in Colab.** Open `training/notebooks/valeria_finetune_colab.ipynb` fresh from GitHub, pick a GPU
runtime, skip sections 1 to 6 and run **section 7** from its first cell (it clones the code, installs the pinned libraries and mounts Drive). It merges, exports,
copies the `.litertlm` to `MyDrive/valeria_runs/mix_r16/litert/`, and scores a sample of the test set with the
exported file. Then on the Mac: `training/scripts/download_run.sh mix_r16 --litert`.

**If the export is Killed (out of RAM):** the Colab cell already runs it with `LOW_MEM=1` (adds `--use_v2=True`,
Converter V2, which streams the weights). If it is still killed, use Runtime → Change runtime type → High-RAM, run
section 7 on Kaggle (about 30 GB RAM, free), or run the same two commands on a Mac with 32 GB+ RAM (there `merge_lora.py` uses `--backend peft` on the CPU automatically; install
`pip install torch transformers peft accelerate pillow` and `uv tool install litert-torch-nightly` first).

**What to look for:** the test prompts in 2b should print one JSON object each, like
`{"category":"laceration","also":[],"emergency":false,...}`. If you see prose or treatment steps instead, the
system prompt or chat template is not being applied: stop and check before going further.

**Photos and the export.** The default export already includes the vision encoder: the export log shows
`task: multimodal_lm` and `export_vision_encoder: True`, so no extra flag is needed. Step 4b tells you whether photos
work in the exported file. See `EXPORT.md` for the open questions.

## Step 3. Compare the base model with the fine-tuned runs

No GPU needed:

```bash
python3 training/scripts/compare_evals.py training/outputs/eval_base training/outputs/eval_text_r16 \
    training/outputs/eval_mix_r16 --out training/outputs/compare.md
```

It prints a table of every metric with the change from base to fine-tuned, accuracy per kind of example, the red
flags the fine-tuned model misses or adds, and (if `predictions.jsonl` was downloaded) which test examples got
fixed or broken. Current numbers, all on the same 944 examples:

| Metric | Base | Text only (r16) | Text + photos (r16) |
|---|---|---|---|
| Category accuracy | 61.4% | 80.3% | **98.9%** |
| Photo accuracy (abrasion/laceration/burn/sprain) | 45.2% | 58.7% | **97.4%** |
| Emergency recall | 66.9% (40 missed) | 98.4% (2 missed) | **100% (0 missed)** |
| False emergency alarms | 8.4% | 0.4% | **0.2%** |
| Exact red flags on emergencies | 62.8% | **94.2%** | 84.3% |
| Asks a question when unclear | 85.7% | 64.3% | **97.6%** |

Worth a look: exact red-flag match **dropped** from 94% (text only) to 84% (text + photos). Every emergency is still
flagged as an emergency, but the specific flags differ. The red-flag error table from `compare_evals.py`
(`eval_text_r16 eval_mix_r16`) shows which flags. The app's rule-based red-flag check covers part of this either way.

For the science fair, remember these are synthetic test sentences and public photos. The separate judged test sets
(60 scenarios, 20 emergencies, 60 photos) are still the real result.

## Step 4. Quick test on your own phone photos

Photos the model has never seen are the honest check, especially for sprains (one training source).

1. Make a folder with one subfolder per category (names from `config/labels.json`):
   ```
   my_photos/abrasion/  my_photos/burn/  my_photos/laceration/  my_photos/sprain/  my_photos/bruise/  my_photos/none/
   ```
   `none` = healthy skin (checks false alarms). A folder named like `laceration+deep_wound` marks red flags.
   Export HEIC photos as JPEG first (Photos → File → Export) unless `pillow-heif` is installed.
2. Turn them into a test file (resized to 768 px, EXIF and location data removed, written under the git-ignored
   `training/data/`):
   ```bash
   python3 training/scripts/make_photo_testset.py ~/Pictures/my_photos
   ```
3. Score them, either way:
   - **4a. GPU model (Colab, section 8):** upload the folder to `MyDrive/valeria_runs/my_photos/` and run section 8.
     It scores the base and fine-tuned model and writes `compare_own_photos.md`.
   - **4b. The exported phone model (Mac, no GPU):**
     ```bash
     uv tool install litert-lm
     python3 training/scripts/eval_litertlm.py --model training/outputs/mix_r16/litert/*.litertlm \
         --data training/data/own_photos/test.jsonl --out training/outputs/eval_own_litert
     ```
     Each line prints `label -> prediction`. If every photo comes back `INVALID`, the export dropped the vision
     encoder even though the export log said `export_vision_encoder: True`: check the log and see `EXPORT.md`.

With fewer than about 30 photos, treat the accuracy as a spot check, not a result. Never move these photos into
training; they are only useful while unseen.

## Step 5. Put it on the phone

```bash
adb push training/outputs/mix_r16/litert/<name>.litertlm /sdcard/Download/
```

**The current app cannot use this file yet.** It still loads a MediaPipe `.task` model (Gemma 3 270M) with a
free-form prompt (`FirstAidSystemPrompt.kt`). The next piece of work is the app update:

1. Replace the MediaPipe engine (`GemmaLlmEngine.kt`) with the LiteRT-LM Android engine and load the `.litertlm`.
2. Send `training/config/system_prompt.txt` word for word as the system instruction (copy it into the app's assets
   at build time so the two can't drift).
3. Parse the triage JSON (`category`, `emergency`, `red_flags`, `clarify`) and map `category` to the verified
   Red Cross/AHA steps. Treat invalid JSON as "unclear".
4. Run the rule-based red-flag check before and after the model; either one saying emergency wins.
5. Measure load time, latency and peak RAM on the phone against the 3 GB budget.
