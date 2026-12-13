#!/usr/bin/env bash
# Convert a merged model folder to a .litertlm file for the phone, then run one test prompt.
#
#   training/scripts/export_litertlm.sh training/outputs/mix_r16/merged training/outputs/mix_r16/litert
#   LOW_MEM=1 training/scripts/export_litertlm.sh ...      # adds --use_v2=True (Converter V2, streams weights; for ~13 GB RAM)
#   EXPORT_FLAGS="--some_flag=x" training/scripts/export_litertlm.sh ...   # extra litert-torch flags, word-split
#
# The default export already uses task=multimodal_lm and keeps the vision encoder (export_vision_encoder=True in the
# export log), so no extra flag is needed for photos.
#
# Needs: litert-torch (uv tool install litert-torch-nightly) and, for the test, litert-lm (uv tool install litert-lm).
# Writes OUT/<name>.litertlm and OUT/valeria_preset.py (the training system prompt, for litert-lm --preset).
# Base command: https://developers.google.com/edge/litert-lm/models/gemma-4
set -euo pipefail

MERGED=${1:?usage: export_litertlm.sh MERGED_DIR OUT_DIR}
OUT=${2:?usage: export_litertlm.sh MERGED_DIR OUT_DIR}
HERE=$(cd "$(dirname "$0")" && pwd)
PROMPT_FILE="$HERE/../config/system_prompt.txt"

[ -f "$MERGED/config.json" ] || { echo "no config.json in $MERGED: run merge_lora.py first"; exit 1; }
command -v litert-torch >/dev/null || { echo "litert-torch not found: uv tool install litert-torch-nightly"; exit 1; }
mkdir -p "$OUT"

EXTRA=()
if [ "${LOW_MEM:-0}" = "1" ]; then
  # Converter V2 streams checkpoint weights instead of loading the whole model into RAM (used in Google's MedGemma 2 codelab).
  EXTRA+=(--use_v2=True)
fi
if [ -n "${EXPORT_FLAGS:-}" ]; then
  read -r -a FLAGS <<< "$EXPORT_FLAGS"
  EXTRA+=("${FLAGS[@]}")
fi

LOG="$OUT/export.log"
rc=0
litert-torch export_hf \
  --model="$MERGED" \
  --output_dir="$OUT" \
  --externalize_embedder \
  --jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm \
  ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$LOG" || rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then
  if [ "$rc" -eq 137 ] || grep -q "Killed" "$LOG"; then
    echo "Export ran out of RAM. Try LOW_MEM=1, a High-RAM Colab runtime, Kaggle (about 30 GB RAM, free), or a machine with 32 GB+ RAM."
  else
    echo "litert-torch export failed (exit $rc), see $LOG"
  fi
  exit "$rc"
fi

MODEL=$(ls "$OUT"/*.litertlm 2>/dev/null | head -1 || true)
[ -n "$MODEL" ] || { echo "export finished but no .litertlm in $OUT"; ls -la "$OUT"; exit 1; }
echo "exported: $MODEL ($(du -h "$MODEL" | cut -f1))"

# litert-lm takes the system prompt from a preset file; the app must send the same text as its system instruction
PRESET="$OUT/valeria_preset.py"
python3 -c 'import sys; print("system_instruction = " + repr(open(sys.argv[1]).read().strip()))' "$PROMPT_FILE" > "$PRESET"

if command -v litert-lm >/dev/null; then
  for q in "i cut my finger on a can lid" "my son fell off his bike, his arm looks bent and he says he can't feel his fingers"; do
    echo "--- $q"
    litert-lm run "$MODEL" --preset="$PRESET" --prompt="$q" || echo "(litert-lm run failed)"
  done
  echo "Expected: a JSON object only, e.g. category laceration for the first, fracture + emergency for the second."
else
  echo "litert-lm not installed, skipping the test prompts (uv tool install litert-lm)"
fi
