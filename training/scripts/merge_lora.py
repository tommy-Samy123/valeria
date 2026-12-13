#!/usr/bin/env python3
"""Merge a trained LoRA adapter into the 16-bit Gemma 4 E2B base, for export to the phone.

  # On Colab (GPU, recommended): same code path as train_gemma4.py --merge
  python training/scripts/merge_lora.py --adapter /content/drive/MyDrive/valeria_runs/mix_r16/lora \
      --out training/outputs/mix_r16/merged

  # On a Mac or any machine without CUDA: plain transformers + peft on the CPU (needs ~24 GB free RAM, slow)
  python training/scripts/merge_lora.py --adapter training/outputs/mix_r16/lora \
      --out training/outputs/mix_r16/merged --backend peft

The adapter was trained on Unsloth's 4-bit copy of the base model. Both backends merge it into the full 16-bit
weights (for peft: `--base`, default unsloth/gemma-4-E2B-it), never into the 4-bit copy.
`lora/` and `checkpoints/checkpoint-968/` hold the same final adapter; use `lora/`, which also has the processor
and chat template. The output folder is about 10 GB.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def merge_unsloth(args) -> None:
    from unsloth import FastVisionModel

    # Load exactly as in training (4-bit base + adapter). save_pretrained_merged("merged_16bit") then merges the
    # adapter into the original 16-bit weights, the same thing train_gemma4.py --merge does.
    model, processor = FastVisionModel.from_pretrained(str(args.adapter), load_in_4bit=True)
    model.save_pretrained_merged(str(args.out), processor, save_method="merged_16bit")


def merge_peft(args) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    print(f"loading base {args.base} ({args.dtype}) on the CPU")
    base = AutoModelForImageTextToText.from_pretrained(args.base, torch_dtype=dtype, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, str(args.adapter))
    model = model.merge_and_unload()
    model.save_pretrained(str(args.out), safe_serialization=True)
    AutoProcessor.from_pretrained(str(args.adapter)).save_pretrained(str(args.out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True, help="the run's lora/ folder")
    ap.add_argument("--out", type=Path, required=True, help="where to write the merged model")
    ap.add_argument("--base", default="unsloth/gemma-4-E2B-it", help="16-bit base model (peft backend only)")
    ap.add_argument("--backend", choices=["auto", "unsloth", "peft"], default="auto",
                    help="auto: unsloth when a CUDA GPU is present, otherwise peft")
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    args = ap.parse_args()

    cfg = args.adapter / "adapter_config.json"
    if not cfg.exists():
        raise SystemExit(f"{cfg} not found: --adapter must be a LoRA folder (e.g. mix_r16/lora)")
    print(f"adapter trained on {json.loads(cfg.read_text()).get('base_model_name_or_path')}")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; delete it or pick another --out")

    backend = args.backend
    if backend == "auto":
        try:
            import torch
            backend = "unsloth" if torch.cuda.is_available() else "peft"
        except ImportError:
            backend = "peft"
    print(f"merging with {backend}")
    (merge_unsloth if backend == "unsloth" else merge_peft)(args)

    # keep the training chat template next to the weights for reference
    for name in ("chat_template.jinja",):
        if (args.adapter / name).exists() and not (args.out / name).exists():
            shutil.copy(args.adapter / name, args.out / name)
    missing = [f for f in ("config.json",) if not (args.out / f).exists()]
    if missing:
        raise SystemExit(f"merge finished but {missing} is missing in {args.out}")
    size = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()) / 1e9
    print(f"saved merged model to {args.out} ({size:.1f} GB)")


if __name__ == "__main__":
    main()
