#!/usr/bin/env bash
# Convert a merged model folder to a .litertlm file for the phone, then run one test prompt.
#
#   training/scripts/export_litertlm.sh training/outputs/mix_r16/merged training/outputs/mix_r16/litert
#   MULTIMODAL=1 training/scripts/export_litertlm.sh ...   # also try to keep the vision encoder (see EXPORT.md)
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
if [ "${MULTIMODAL:-0}" = "1" ]; then
  # --task=multimodal_lm comes from Google's MedGemma 2 conversion codelab (a Gemma 4 family model with images).
  # It is not on the plain Gemma 4 page, so check the result with a photo before relying on it.
  EXTRA+=(--task=multimodal_lm)
fi

litert-torch export_hf \
  --model="$MERGED" \
  --output_dir="$OUT" \
  --externalize_embedder \
  --jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm \
  ${EXTRA[@]+"${EXTRA[@]}"}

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
