#!/usr/bin/env python3
"""Score the exported .litertlm model (what will run on the phone) with the litert-lm CLI. No GPU needed.

Use it to check that the export and quantization didn't change the answers, and for your own photos:

  # a quick sample of the regular test sets (each row starts the CLI once, so it is slow: use --limit)
  python3 training/scripts/eval_litertlm.py --model training/outputs/mix_r16/litert/model.litertlm \
      --data training/data/text/test.jsonl training/data/images/test.jsonl --limit 60 \
      --out training/outputs/eval_litert_mix_r16

  # your own phone photos (make the test set first with make_photo_testset.py)
  python3 training/scripts/eval_litertlm.py --model training/outputs/mix_r16/litert/model.litertlm \
      --data training/data/own_photos/test.jsonl --out training/outputs/eval_own_litert

  # compare with the GPU numbers
  python3 training/scripts/compare_evals.py training/outputs/eval_mix_r16 training/outputs/eval_litert_mix_r16

The system prompt goes in through a litert-lm preset file (system_instruction), the same way the app must send it.
Photos go in with --attachment; if the export dropped the vision encoder, photo rows fail and show up as invalid JSON.
Writes predictions.jsonl, report.json and confusion.csv in the same format as evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import DATA_ROOT, parse_json, score, user_text  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help=".litertlm file")
    ap.add_argument("--data", type=Path, nargs="+", required=True, help="test .jsonl files (evaluate.py format)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N rows per file (0 = all)")
    ap.add_argument("--backend", default="cpu", help="litert-lm --backend (cpu or gpu)")
    ap.add_argument("--vision-backend", default="cpu")
    ap.add_argument("--timeout", type=int, default=300, help="seconds per row")
    ap.add_argument("--cli", default="litert-lm", help="litert-lm command (e.g. 'uvx litert-lm')")
    args = ap.parse_args()

    cli = args.cli.split()
    if not shutil.which(cli[0]):
        raise SystemExit(f"{cli[0]} not found: uv tool install litert-lm  (or pip install litert-lm)")
    if not args.model.exists():
        raise SystemExit(f"{args.model} not found")
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for p in args.data:
        file_rows = [json.loads(l) for l in open(p) if l.strip()]
        rows += file_rows[: args.limit] if args.limit else file_rows

    preds = []
    for i, ex in enumerate(rows):
        system = " ".join(c["text"] for c in ex["messages"][0]["content"] if c["type"] == "text")
        preset = args.out / "preset.py"  # rewritten only if the system prompt differs between rows
        if not preset.exists() or preset.read_text() != f"system_instruction = {system!r}\n":
            preset.write_text(f"system_instruction = {system!r}\n")
        text, images = [], []
        for c in ex["messages"][1]["content"]:
            if c["type"] == "text":
                text.append(c["text"])
            else:
                p = Path(c["image"])
                images.append(p if p.is_absolute() else DATA_ROOT / p)
        cmd = cli + ["run", str(args.model), f"--backend={args.backend}", f"--preset={preset}",
                     f"--prompt={' '.join(text) or 'What injury is this?'}"]
        if images:
            cmd.append(f"--vision-backend={args.vision_backend}")
            cmd += [f"--attachment={p}" for p in images]
        t0 = time.time()
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            raw = res.stdout if res.returncode == 0 else f"[exit {res.returncode}] {res.stdout}\n{res.stderr[-800:]}"
        except subprocess.TimeoutExpired:
            raw = "[timeout]"
        pred = parse_json(raw) if not raw.startswith("[") else None
        preds.append({"id": ex.get("id"), "kind": ex.get("kind"), "user": user_text(ex), "label": ex["label"],
                      "raw": raw, "pred": pred, "latency_s": round(time.time() - t0, 3)})
        got = (pred or {}).get("category", "INVALID")
        print(f"{i + 1}/{len(rows)}  {ex['label']['category']:>10} -> {got:<10} {user_text(ex)[:70]}")
        if i == 0 and pred is None:
            print("first answer was not valid JSON; raw output:\n" + raw[-1500:])

    with open(args.out / "predictions.jsonl", "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    report, matrix = score(preds)
    report["note"] = "latency includes loading the model for every row"
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    with open(args.out / "confusion.csv", "w") as f:
        f.write("\n".join(",".join(map(str, r)) for r in matrix) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "missed_emergency_examples"}, indent=2))


if __name__ == "__main__":
    main()
