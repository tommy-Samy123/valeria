# Make the phone model (.litertlm) on Kaggle

Free Colab doesn't have enough memory or time for the export. Kaggle is free, has about 30 GB of RAM, and keeps
running for up to 12 hours with your browser closed. You do this once. It takes about 10 minutes of clicking,
then an hour or more of waiting.

You need the `lora` folder from Drive (`MyDrive/valeria_runs/mix_r16/lora`). You already have it in
`~/Downloads/valeria_runs/mix_r16/lora` on the Mac mini.

## 1. Kaggle account (once)
1. Go to https://www.kaggle.com and sign in (Google sign-in is fine).
2. Click your profile picture (top right) → **Settings** → **Phone verification** → verify your phone.
   Kaggle needs this before it allows GPUs and internet access in notebooks.

## 2. Upload the adapter as a private dataset
1. Left menu → **Datasets** → **+ New Dataset**.
2. Drag in **all files inside** the `lora` folder (`adapter_model.safetensors`, `adapter_config.json`,
   `tokenizer.json`, `chat_template.jinja`, and the rest).
   Optional: also drag in `requirements-lock.txt` (same library versions as training) and `data.zip`
   (lets the notebook score the exported model at the end).
3. Title: `valeria-mix-r16-lora`. Leave it **Private**. Click **Create**, and wait until the upload finishes.

## 3. Open the export notebook
1. Left menu → **Code** → **+ New Notebook**.
2. Menu **File** → **Import Notebook** → **GitHub** tab → paste
   `https://github.com/tommy-Samy123/valeria/blob/main/training/notebooks/valeria_export_kaggle.ipynb`
   → pick that file → **Import**.
   (Or download the .ipynb from GitHub and use **File** → **Import Notebook** → **File**.)
3. In the right-hand panel (click the **>|** arrow at the top right if it's hidden):
   - **Session options** → **Accelerator** → **GPU T4 x2**.
   - **Session options** → **Internet** → **On**.
   - **Input** → **+ Add Input** → **Your Work** / **Datasets** → find `valeria-mix-r16-lora` → **+**.

## 4. Run it in the background
1. Top right → **Save Version** → choose **Save & Run All (Commit)** → **Save**.
2. You can close the browser now. Kaggle runs every cell on its own.
3. To check on it: **Code** → **Your Work** → the notebook → **Versions** (it shows "Running", then "Complete" or
   "Error"). Open the version to see the log.

What the cells do: find your adapter → install libraries → merge the adapter into the full model (~10 min) →
install the converter → export (the long step) → save the file → ask the model two test questions.

## 5. Download the phone model
1. When the version shows **Complete**, open it → **Output** tab.
2. Download `valeria_mix_r16.litertlm` (about 2.6 GB) and `valeria_preset.py`.
3. On the Mac, put both in `training/outputs/mix_r16/litert/` in the repo.
4. Look at the end of the log (cell 7): each test answer should be **one JSON object**, like
   `{"category":"laceration","also":[],"emergency":false,...}`. If you see prose or first-aid steps instead,
   stop and send me the log.

Then continue with step 4 of `training/NEXT_STEPS.md` (testing your own photos with `eval_litertlm.py`).

## If it fails
Open the version's log and scroll to the first red error.
- **"No adapter_config.json under /kaggle/input"**: the dataset wasn't added (step 3.3), or the files went into a
  sub-folder. Both are fine as long as `adapter_config.json` is somewhere in the dataset.
- **"export failed (exit -9)" or "Killed"**: out of RAM. Check that the first code cell says `USE_V2 = True`
  (the low-memory setting). If it does, send me the log.
- **"TensorFlow OK" is missing in cell 4**: the converter's TensorFlow install failed. Send me the log.
- **Version stopped after 12 hours**: send me the log; the export may need different settings.
- Anything else: copy the last ~40 lines of the log into the thread.
