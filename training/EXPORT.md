# Exporting the fine-tuned model to the phone (LiteRT-LM)

Step-by-step walkthrough with the scripts: [`NEXT_STEPS.md`](NEXT_STEPS.md). This file has the underlying commands
and the open questions.

Get a full 16-bit Hugging Face checkpoint first, either by training with `--merge` or from a finished adapter:
`python training/scripts/merge_lora.py --adapter <run>/lora --out training/outputs/<run>/merged`.
`training/scripts/export_litertlm.sh` runs the commands below.

```bash
uv tool install litert-torch-nightly

litert-torch export_hf \
  --model=training/outputs/mix_r16/merged \
  --output_dir=training/outputs/mix_r16/litert \
  --externalize_embedder \
  --jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm

# Quick desktop check before copying to the phone (uv tool install litert-lm).
# The system prompt goes in through a preset file; export_litertlm.sh writes valeria_preset.py.
litert-lm run training/outputs/mix_r16/litert/model.litertlm \
  --preset=training/outputs/mix_r16/litert/valeria_preset.py \
  --prompt="i cut my finger on a can lid"

# With a photo (only works if the vision encoder was kept)
litert-lm run training/outputs/mix_r16/litert/model.litertlm \
  --preset=training/outputs/mix_r16/litert/valeria_preset.py \
  --vision-backend=cpu --attachment=photo.jpg --prompt="What injury is this?"
```

CLI flags: https://developers.google.com/edge/litert-lm/cli/usage

This is Google's published command for Gemma 4, taken from
https://developers.google.com/edge/litert-lm/models/gemma-4. Their example passes the hub id
`google/gemma-4-E2B-it` to `--model`.

## Check these before relying on the export
1. **Does `--model` accept a local folder?** Google's MedGemma 2 codelab
   (https://codelabs.developers.google.com/codelabs/medgemma2-e4b-google-tensor) passes a local merged folder, so it
   should. If it doesn't, push the merged model to a *private* Hugging Face repo and pass that id.
2. **Is the vision encoder kept?** Some community Gemma 4 `.litertlm` conversions are text-only. The same codelab exports
   with `--task=multimodal_lm` (plus Tensor-NPU-specific flags we don't use). Our default export already does this: the
   export log shows `task: multimodal_lm` and `export_vision_encoder: True`, so no extra flag is needed.
   Check with a photo (`eval_litertlm.py` on `make_photo_testset.py` output, or the command above). If images are dropped,
   use the small CNN classifier for photos (see `docs/LLM_FINETUNE_PLAN.md` §2).
3. **Does quantization change answers?** `eval_litertlm.py --limit 60` scores the exported file on the test sets with
   `litert-lm`; compare with the GPU numbers using `compare_evals.py eval_mix_r16 eval_litert_mix_r16`.
4. **Size and RAM:** expect a file of about 2.6 GB. Measure peak memory with Android Studio Profiler against the 3 GB constraint.

**If the export is Killed (out of RAM):** run it as `LOW_MEM=1 export_litertlm.sh ...` (adds `--use_v2=True`, Converter V2,
which streams the weights), or use a High-RAM Colab runtime, Kaggle (about 30 GB RAM, free), or a Mac with 32 GB+.
