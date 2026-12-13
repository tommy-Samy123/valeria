#!/usr/bin/env python3
"""Turn your own phone photos into a small test set that evaluate.py can score.

Put the photos in one folder per category (folder names from config/labels.json):

  my_photos/
    abrasion/IMG_0012.jpg
    burn/IMG_0040.HEIC.jpg
    laceration+deep_wound/IMG_0101.jpg     # "+flag" marks red flags; then emergency = true
    none/IMG_0200.jpg                      # healthy skin, to check for false alarms

  python3 training/scripts/make_photo_testset.py my_photos           # writes training/data/own_photos/test.jsonl
  python training/scripts/evaluate.py --model training/outputs/mix_r16/lora \
      --data training/data/own_photos/test.jsonl --out training/outputs/eval_own_mix_r16   # GPU (Colab)
  python training/scripts/evaluate.py --model unsloth/gemma-4-E2B-it \
      --data training/data/own_photos/test.jsonl --out training/outputs/eval_own_base
  python3 training/scripts/compare_evals.py training/outputs/eval_own_base training/outputs/eval_own_mix_r16

Photos are resized to <= 768 px (same as training) and EXIF orientation is applied; GPS and other EXIF data are
dropped from the copies. Copies go under training/data/, which git ignores, so personal photos are never committed.
Never add these photos to training: they are only useful as an unseen test.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"  # evaluate.py resolves relative image paths against this folder
SYSTEM_PROMPT = (ROOT / "config" / "system_prompt.txt").read_text().strip()
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", type=Path, help="folder with one subfolder per category")
    ap.add_argument("--name", default="own_photos", help="output folder under training/data/")
    ap.add_argument("--prompt", action="append",
                    help="text sent with each photo; repeat for several rows per photo (default: one row, "
                         "'What injury is this?'). Use --prompt '' for photo only.")
    ap.add_argument("--max-side", type=int, default=768)
    args = ap.parse_args()
    prompts = args.prompt if args.prompt is not None else ["What injury is this?"]

    labels = json.loads((ROOT / "config" / "labels.json").read_text())
    categories, flags_ok = set(labels["categories"]), set(labels["red_flags"])  # dict keys

    out = DATA_ROOT / args.name
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    rows, counts = [], Counter()
    for sub in sorted(d for d in args.photos.iterdir() if d.is_dir()):
        cat, *flags = sub.name.split("+")
        if cat not in categories:
            raise SystemExit(f"folder '{sub.name}': '{cat}' is not a category in labels.json ({sorted(categories)})")
        bad = [f for f in flags if f not in flags_ok]
        if bad:
            raise SystemExit(f"folder '{sub.name}': unknown red flags {bad} (see labels.json)")
        for p in sorted(sub.iterdir()):
            if p.suffix.lower() not in EXTS:
                continue
            try:
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            except Exception as e:  # HEIC needs pillow-heif; export as JPEG from Photos otherwise
                print(f"skip {p}: {e}")
                continue
            im.thumbnail((args.max_side, args.max_side))
            dest = img_out / sub.name / (p.stem + ".jpg")
            dest.parent.mkdir(parents=True, exist_ok=True)
            im.save(dest, quality=90)  # saved without EXIF
            label = {"category": cat, "also": [], "emergency": bool(flags), "red_flags": flags,
                     "body_part": None, "clarify": None}
            rel = str(dest.relative_to(DATA_ROOT))
            for i, prompt in enumerate(prompts):
                user = [{"type": "image", "image": rel}] + ([{"type": "text", "text": prompt}] if prompt else [])
                rows.append({
                    "id": f"{args.name}/{sub.name}/{p.stem}#{i}", "kind": "image", "label": label,
                    "messages": [
                        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": [{"type": "text", "text": json.dumps(label, separators=(",", ":"))}]},
                    ],
                })
            counts[sub.name] += 1
    if not rows:
        raise SystemExit(f"no photos found in subfolders of {args.photos}")
    with open(out / "test.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{sum(counts.values())} photos, {len(rows)} test rows: {dict(counts)}")
    print(f"wrote {out / 'test.jsonl'}")
    if sum(counts.values()) < 30:
        print("note: with fewer than ~30 photos the accuracy number is very noisy; treat it as a spot check")


if __name__ == "__main__":
    main()
