"""Merge images generated elsewhere (e.g. Kaggle shards) into the main image folder.

    python -m compbench.merge_images --zip kaggle/sdxl_kaggle.zip --split test --model sdxl

The zip holds one or more folders <model>_<tag>/ (PNGs + generation_log.jsonl), as written by
`generate --tag`. Each image is copied only if its SHA-256 matches its log line and its id is
not already present; log lines are appended to <split>/<model>/generation_log.jsonl, so every
merged image keeps its own record (GPU, generator device, library versions).
Run it while no local `generate` is writing to the same model folder.
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

from .common import IMAGES_DIR, append_jsonl, iter_jsonl, sha256_file


def merge(zip_path: Path, split: str, model: str) -> dict:
    dest = IMAGES_DIR / split / model
    dest.mkdir(parents=True, exist_ok=True)
    have = {r["image_id"] for r in iter_jsonl(dest / "generation_log.jsonl")}
    stats = {"merged": 0, "already_present": 0, "bad_hash": 0, "missing_png": 0}
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        logs = sorted(Path(tmp).rglob("generation_log.jsonl"))
        if not logs:
            raise SystemExit(f"No generation_log.jsonl inside {zip_path}")
        for log in logs:
            for r in iter_jsonl(log):
                if r.get("model") != model:
                    continue
                if r["image_id"] in have:
                    stats["already_present"] += 1
                    continue
                png = log.parent / f"{r['image_id']}.png"
                if not png.exists():
                    stats["missing_png"] += 1
                    continue
                if sha256_file(png) != r["sha256"]:
                    stats["bad_hash"] += 1
                    continue
                shutil.copy2(png, dest / png.name)
                append_jsonl(dest / "generation_log.jsonl", {**r, "merged_from": zip_path.name})
                have.add(r["image_id"])
                stats["merged"] += 1
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--model", required=True, choices=["sd15", "sdxl"])
    args = ap.parse_args()
    s = merge(args.zip, args.split, args.model)
    n = sum(1 for _ in iter_jsonl(IMAGES_DIR / args.split / args.model / "generation_log.jsonl"))
    print(f"merged {s['merged']} (already present {s['already_present']}, bad hash {s['bad_hash']}, "
          f"missing png {s['missing_png']}); {args.model}/{args.split} now has {n} logged images")


if __name__ == "__main__":
    main()
