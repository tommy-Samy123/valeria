#!/usr/bin/env python3
"""Download the image datasets listed in training/config/image_sources.json from Roboflow Universe.

Needs a free Roboflow account and API key (https://app.roboflow.com -> Settings -> API Keys):
  export ROBOFLOW_API_KEY=...        # never commit this
  pip install -r training/requirements-data.txt
  python3 training/scripts/download_images.py               # all enabled sources
  python3 training/scripts/download_images.py --only ankle_sprain
  python3 training/scripts/download_images.py --inspect        # list versions, image counts, classes; no download
  python3 training/scripts/download_images.py --inspect --stage v2
  python3 training/scripts/download_images.py --stage v2 --include-disabled --keep-going   # all v2 candidates

Sources marked "local": true (e.g. own_photos) are never downloaded; put the files in place by hand.

For v2 candidates the export format follows the project type Roboflow reports (classification -> "folder",
everything else -> "coco"), because the "format" in the config is a guess until the source has been inspected.

Raw exports land in training/data/raw/<source name>/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def latest_version(project, explicit: int | None):
    """Return the Version object to export: the explicit one, or the newest that exists."""
    if explicit:
        return project.version(explicit)
    try:  # one request; also finds version numbers above 20
        numbers = sorted(int(str(v.version).rsplit("/", 1)[-1]) for v in project.versions())
        if numbers:
            return project.version(numbers[-1])
    except Exception:
        pass
    for n in range(20, 0, -1):
        try:
            v = project.version(n)
            return v
        except Exception:
            continue
    raise RuntimeError("no published dataset version found (fork it and generate a version)")


def export_format(project, src: dict) -> str:
    """Pick the export format from the project type; fall back to the config's guess."""
    ptype = str(getattr(project, "type", "") or "").lower()
    if not ptype or not src.get("stage"):  # the v1 sources keep the format they were checked with
        return src["format"]
    if "classification" in ptype:
        return "multiclass" if getattr(project, "multilabel", False) else "folder"
    return "coco-segmentation" if "semantic" in ptype else "coco"


def inspect(rf, src: dict) -> None:
    """Print what Roboflow reports for a source, so candidates can be checked before enabling them."""
    print(f"\n== {src['name']}  ({src['license']} per config)  {src['url']}")
    try:
        project = rf.workspace(src["workspace"]).project(src["project"])
    except Exception as e:
        print(f"   cannot open project: {e}")
        return
    for attr in ("type", "images", "classes", "splits"):
        print(f"   {attr}: {getattr(project, attr, '?')}")
    print(f"   export format that will be used: {export_format(project, src)}")
    try:
        versions = project.versions()
        print(f"   published versions: {[getattr(v, 'version', v) for v in versions] or 'none (fork it first)'}")
    except Exception as e:
        print(f"   versions: unknown ({e})")
    unmapped = [c for c in (getattr(project, "classes", None) or {}) if "*" not in src["class_map"]
                and " ".join(c.lower().replace("-", " ").replace("_", " ").split())
                not in {" ".join(k.lower().replace("-", " ").replace("_", " ").split()) for k in src["class_map"]}]
    if unmapped:
        print(f"   classes not in class_map (will be dropped): {unmapped}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="source names to download")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--inspect", action="store_true",
                    help="print license, type, image count, classes and versions for each source (disabled too)")
    ap.add_argument("--stage", help='only sources with this "stage" value, e.g. v2')
    ap.add_argument("--include-disabled", action="store_true",
                    help="also download sources with enabled=false (v2 candidates; --only already does this)")
    ap.add_argument("--keep-going", action="store_true",
                    help="if one source fails (e.g. no published version), report it and continue with the rest")
    args = ap.parse_args()

    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("Set ROBOFLOW_API_KEY first (Roboflow -> Settings -> API Keys).")

    from roboflow import Roboflow  # imported late so --help works without the package

    rf = Roboflow(api_key=key)
    sources = json.loads((ROOT / "config" / "image_sources.json").read_text())["sources"]
    done: list[str] = []
    failed: dict[str, str] = {}
    for src in sources:
        if args.only and src["name"] not in args.only:
            continue
        if args.stage and src.get("stage") != args.stage:
            continue
        if src.get("local"):
            print(f"skip {src['name']}: local source, add files by hand under {args.out / src['name']}")
            continue
        if args.inspect:
            inspect(rf, src)
            continue
        if not src.get("enabled") and not args.only and not args.include_disabled:
            print(f"skip {src['name']}: disabled ({(src.get('_why_disabled') or src.get('_why_v2') or '')[:80]}...)")
            continue
        if "YOUR_WORKSPACE" in src["workspace"]:
            print(f"skip {src['name']}: workspace not filled in (fork it first, see image_sources.json)")
            continue
        dest = args.out / src["name"]
        if dest.exists() and any(dest.iterdir()):
            print(f"skip {src['name']}: already downloaded at {dest}")
            done.append(src["name"])
            continue
        print(f"downloading {src['name']} ({src['license']}) from {src['url']}")
        try:
            project = rf.workspace(src["workspace"]).project(src["project"])
            version = latest_version(project, src.get("version"))
            fmt = export_format(project, src)
            version.download(fmt, location=str(dest), overwrite=True)
        except Exception as e:
            if not args.keep_going:
                raise
            print(f"  FAILED {src['name']}: {type(e).__name__}: {e}")
            failed[src["name"]] = f"{type(e).__name__}: {e}"
            continue
        info = dict(src, format=fmt, downloaded_version=str(getattr(version, "version", "")),
                    project_type=str(getattr(project, "type", "")))
        (dest / "SOURCE.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
        print(f"  -> {dest} ({fmt})")
        done.append(src["name"])

    if not args.inspect:
        print(f"\navailable: {done or 'none'}")
        if failed:
            print("failed (left out of the dataset):")
            for name, why in failed.items():
                print(f"  {name}: {why}")


if __name__ == "__main__":
    main()
