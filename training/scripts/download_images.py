#!/usr/bin/env python3
"""Download the image datasets listed in training/config/image_sources.json from Roboflow Universe.

Needs a free Roboflow account and API key (https://app.roboflow.com -> Settings -> API Keys):
  export ROBOFLOW_API_KEY=...        # never commit this
  pip install -r training/requirements-data.txt
  python3 training/scripts/download_images.py               # all enabled sources
  python3 training/scripts/download_images.py --only ankle_sprain
  python3 training/scripts/download_images.py --inspect        # list versions, image counts, classes; no download
  python3 training/scripts/download_images.py --inspect --stage v2

Sources marked "local": true (e.g. own_photos) are never downloaded; put the files in place by hand.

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
    for n in range(20, 0, -1):
        try:
            v = project.version(n)
            return v
        except Exception:
            continue
    raise RuntimeError("no published dataset version found (fork it and generate a version)")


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
    args = ap.parse_args()

    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("Set ROBOFLOW_API_KEY first (Roboflow -> Settings -> API Keys).")

    from roboflow import Roboflow  # imported late so --help works without the package

    rf = Roboflow(api_key=key)
    sources = json.loads((ROOT / "config" / "image_sources.json").read_text())["sources"]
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
        if not src.get("enabled") and not args.only:
            print(f"skip {src['name']}: disabled ({src.get('_why_disabled', '')[:80]}...)")
            continue
        dest = args.out / src["name"]
        if dest.exists() and any(dest.iterdir()):
            print(f"skip {src['name']}: already downloaded at {dest}")
            continue
        print(f"downloading {src['name']} ({src['license']}) from {src['url']}")
        project = rf.workspace(src["workspace"]).project(src["project"])
        version = latest_version(project, src.get("version"))
        version.download(src["format"], location=str(dest), overwrite=True)
        (dest / "SOURCE.json").write_text(json.dumps(src, indent=2))
        print(f"  -> {dest}")


if __name__ == "__main__":
    main()
