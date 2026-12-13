#!/usr/bin/env python3
"""Compare evaluate.py results side by side, e.g. the base model against the fine-tuned runs.

  python3 training/scripts/compare_evals.py training/outputs/eval_base training/outputs/eval_text_r16 \
      training/outputs/eval_mix_r16 --out training/outputs/compare.md

Each folder needs report.json; predictions.jsonl (optional) adds the example-level sections:
which examples the last run fixed or broke compared with the first, and which red flags the last run
misses or adds. Runs on any machine, no GPU.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROWS = [
    ("examples", "Test examples", "n"),
    ("valid_json_rate", "Valid JSON", "%"),
    ("category_accuracy", "Category accuracy", "%"),
    ("core4_photo_accuracy", "Photo accuracy (abrasion/laceration/burn/sprain)", "%"),
    ("emergency_recall", "Emergency recall (higher is safer)", "%"),
    ("emergency_missed", "Emergencies missed", "n"),
    ("emergency_false_alarm_rate", "False emergency alarms", "%"),
    ("red_flags_exact_match_on_emergencies", "Exact red flags on emergencies", "%"),
    ("unclear_asks_question_rate", "Asks a question when unclear", "%"),
    ("mean_latency_s", "Mean latency on the eval GPU (s)", "s"),
]


def fmt(v, kind):
    if v is None:
        return "n/a"
    return f"{v * 100:.1f}%" if kind == "%" else f"{v:.2f}" if kind == "s" else str(v)


def delta(a, b, kind):
    if a is None or b is None or kind == "s":
        return ""
    d = (b - a) * 100 if kind == "%" else b - a
    return f"{d:+.1f} pts" if kind == "%" else f"{d:+d}"


def load_preds(d: Path) -> dict | None:
    p = d / "predictions.jsonl"
    if not p.exists():
        return None
    out = {}
    for line in open(p):
        if line.strip():
            r = json.loads(line)
            out[(r.get("kind"), r.get("id") or r["user"])] = r
    return out


def cat(r):
    return (r.get("pred") or {}).get("category")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("evals", type=Path, nargs="+", help="eval folders, first = reference (usually eval_base)")
    ap.add_argument("--out", type=Path, help="also write the comparison to this markdown file")
    ap.add_argument("--examples", type=int, default=15, help="example lines to list per section")
    args = ap.parse_args()

    reports = []
    for d in args.evals:
        f = d / "report.json"
        if not f.exists():
            raise SystemExit(f"{f} not found")
        reports.append(json.loads(f.read_text()))
    names = [d.name for d in args.evals]
    first, last = reports[0], reports[-1]

    lines = ["# Evaluation comparison", ""]
    if len({r.get("examples") for r in reports}) > 1:
        lines += ["**Warning:** the runs were scored on different numbers of examples, so they are not directly comparable.", ""]
    head = ["Metric"] + names + ([f"{names[-1]} vs {names[0]}"] if len(names) > 1 else [])
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key, label, kind in ROWS:
        vals = [r.get(key) for r in reports]
        row = [label] + [fmt(v, kind) for v in vals]
        if len(names) > 1:
            row.append(delta(vals[0], vals[-1], kind))
        lines.append("| " + " | ".join(row) + " |")

    kinds = sorted({k for r in reports for k in (r.get("category_accuracy_by_kind") or {})})
    if kinds:
        lines += ["", "## Category accuracy by kind of example", "", "| Kind | " + " | ".join(names) + " |",
                  "|" + "---|" * (len(names) + 1)]
        for k in kinds:
            lines.append(f"| {k} | " + " | ".join(fmt((r.get("category_accuracy_by_kind") or {}).get(k), "%") for r in reports) + " |")

    if last.get("missed_emergency_examples"):
        lines += ["", f"## Emergencies {names[-1]} still misses", ""] + [f"- {u}" for u in last["missed_emergency_examples"]]

    pa, pb = load_preds(args.evals[0]), load_preds(args.evals[-1])
    if pb:
        # red-flag errors of the last run on true emergencies
        missing, extra = Counter(), Counter()
        for r in pb.values():
            if r["label"]["emergency"]:
                want, got = set(r["label"]["red_flags"]), set((r.get("pred") or {}).get("red_flags") or [])
                missing.update(want - got)
                extra.update(got - want)
        if missing or extra:
            lines += ["", f"## Red-flag errors of {names[-1]} on emergencies", "",
                      "| Red flag | Missed (label had it) | Added (label didn't) |", "|---|---|---|"]
            for f in sorted(set(missing) | set(extra), key=lambda f: -(missing[f] + extra[f])):
                lines.append(f"| {f} | {missing[f]} | {extra[f]} |")
    if pa and pb and len(names) > 1:
        shared = pa.keys() & pb.keys()
        fixed = [k for k in shared if cat(pa[k]) != pa[k]["label"]["category"] and cat(pb[k]) == pb[k]["label"]["category"]]
        broke = [k for k in shared if cat(pa[k]) == pa[k]["label"]["category"] and cat(pb[k]) != pb[k]["label"]["category"]]
        lines += ["", f"## Example-level: {names[-1]} vs {names[0]} ({len(shared)} shared examples)", "",
                  f"- Fixed (wrong before, right now): **{len(fixed)}**",
                  f"- Broken (right before, wrong now): **{len(broke)}**"]
        for title, keys in (("Broken", broke), ("Fixed", fixed)):
            if keys:
                lines += ["", f"### {title} (first {min(args.examples, len(keys))})", "",
                          "| Kind | Input | Label | " + names[0] + " | " + names[-1] + " |", "|---|---|---|---|---|"]
                for k in sorted(keys, key=str)[: args.examples]:
                    a, b = pa[k], pb[k]
                    user = a["user"].replace("|", "/")[:110]
                    lines.append(f"| {a.get('kind')} | {user} | {a['label']['category']} | {cat(a)} | {cat(b)} |")

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
