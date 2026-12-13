#!/usr/bin/env bash
# Copy a finished training run from Google Drive (MyDrive/valeria_runs) into training/outputs/.
#
#   training/scripts/download_run.sh                     # mix_r16 adapter + all eval reports (~180 MB)
#   training/scripts/download_run.sh text_r16            # another run
#   training/scripts/download_run.sh mix_r16 --litert    # also the exported phone model (~2.6 GB), if you exported in Colab
#   training/scripts/download_run.sh mix_r16 --checkpoint --data   # also the last checkpoint and data.zip
#
# Where it reads from, first match wins:
#   1. $VALERIA_RUNS, a folder path (e.g. an unzipped download from drive.google.com)
#   2. Google Drive for desktop: ~/Library/CloudStorage/GoogleDrive-*/My Drive/valeria_runs
#   3. rclone remote $RCLONE_REMOTE (default "gdrive"), set up once with `rclone config`
set -euo pipefail

RUN=mix_r16; WANT_CKPT=0; WANT_DATA=0; WANT_LITERT=0
for a in "$@"; do
  case "$a" in
    --checkpoint) WANT_CKPT=1 ;; --data) WANT_DATA=1 ;; --litert) WANT_LITERT=1 ;;
    -h|--help) sed -n 2,14p "$0"; exit 0 ;;
    -*) echo "unknown option $a"; exit 1 ;;
    *) RUN=$a ;;
  esac
done

REPO=$(cd "$(dirname "$0")/../.." && pwd)
DEST="$REPO/training/outputs"
mkdir -p "$DEST"

SRC=""; MODE=""
if [ -n "${VALERIA_RUNS:-}" ]; then
  SRC=$VALERIA_RUNS; MODE=local
else
  for d in "$HOME"/Library/CloudStorage/GoogleDrive-*/"My Drive"/valeria_runs; do
    [ -d "$d" ] && { SRC=$d; MODE=local; break; }
  done
fi
if [ -z "$SRC" ] && command -v rclone >/dev/null; then
  REMOTE=${RCLONE_REMOTE:-gdrive}
  if rclone listremotes | grep -qx "$REMOTE:"; then SRC="$REMOTE:valeria_runs"; MODE=rclone; fi
fi
if [ -z "$SRC" ]; then
  cat <<MSG
Could not find valeria_runs. Pick one:
  a) Install Google Drive for desktop (https://www.google.com/drive/download/), sign in, and run this again.
  b) brew install rclone && rclone config   (new remote named "gdrive", type "drive"), then run this again.
  c) In drive.google.com, download MyDrive/valeria_runs, unzip it, and run:
     VALERIA_RUNS=~/Downloads/valeria_runs $0 $*
MSG
  exit 1
fi
echo "reading from $SRC"

copy() {  # copy REL from Drive to training/outputs/REL (file or folder); skips if missing
  local rel=$1
  mkdir -p "$DEST/$(dirname "$rel")"
  if [ "$MODE" = rclone ]; then
    if rclone lsf "$SRC/$rel" >/dev/null 2>&1; then
      echo "  $rel"; rclone copyto --progress "$SRC/$rel" "$DEST/$rel"
    else echo "  (not in Drive: $rel)"; fi
  elif [ -e "$SRC/$rel" ]; then
    echo "  $rel"; cp -R "$SRC/$rel" "$DEST/$(dirname "$rel")/"
  else echo "  (not in Drive: $rel)"; fi
}

copy "$RUN/lora"
copy "$RUN/run_args.json"
for e in $(printf "%s\n" eval_base eval_text_r16 eval_mix_r16 "eval_$RUN" | sort -u); do copy "$e"; done
copy requirements-lock.txt
[ $WANT_LITERT = 1 ] && copy "$RUN/litert"
if [ $WANT_CKPT = 1 ]; then
  # newest checkpoint only (optimizer state etc.); needed only to continue training, not for export
  if [ "$MODE" = rclone ]; then LAST=$(rclone lsf --dirs-only "$SRC/$RUN/checkpoints" | sort -t- -k2 -n | tail -1 | tr -d /)
  else LAST=$(ls "$SRC/$RUN/checkpoints" | sort -t- -k2 -n | tail -1); fi
  [ -n "$LAST" ] && copy "$RUN/checkpoints/$LAST"
fi
if [ $WANT_DATA = 1 ]; then
  copy data.zip
  [ -f "$DEST/data.zip" ] && unzip -qo "$DEST/data.zip" -d "$REPO/training/" && echo "  unzipped into training/data"
fi

echo; echo "in training/outputs:"; ls "$DEST"
[ -f "$DEST/$RUN/lora/adapter_model.safetensors" ] && echo "adapter OK: $DEST/$RUN/lora" \
  || echo "warning: $DEST/$RUN/lora/adapter_model.safetensors is missing"
