"""Merge detection caches produced elsewhere (e.g. Kaggle shards) into the main cache.

    python -m compbench.merge_detections --zip kaggle/sd15_detect_kaggle.zip --split test --model sd15

Every *.jsonl inside the zip is read; a record is appended to data/detections/<split>_<model>.jsonl
only if it parses, belongs to <model>/<split>, and its image_id is not already there. Detection
caches are threshold-free, so where they were computed does not affect any verdict rule.
Run it while no local `detect` is writing to the same cache.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

from .common import DETECTIONS_DIR, append_jsonl, iter_jsonl


def merge(zip_path: Path, split: str, model: str) -> dict:
    dest = DETECTIONS_DIR / f"{split}_{model}.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = {r["image_id"] for r in iter_jsonl(dest)}
    stats = {"merged": 0, "already_present": 0, "skipped": 0}
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        for f in sorted(Path(tmp).rglob("*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    stats["skipped"] += 1
                    continue
                if r.get("model") != model or r.get("split") != split or "nouns" not in r:
                    stats["skipped"] += 1
                    continue
                if r["image_id"] in have:
                    stats["already_present"] += 1
                    continue
                append_jsonl(dest, {**r, "detected_on": zip_path.name})
                have.add(r["image_id"])
                stats["merged"] += 1
    stats["total"] = len(have)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--model", required=True, choices=["sd15", "sdxl"])
    args = ap.parse_args()
    s = merge(args.zip, args.split, args.model)
    print(f"merged {s['merged']} (already present {s['already_present']}, skipped {s['skipped']}); "
          f"{args.split}_{args.model}.jsonl now has {s['total']} images")


if __name__ == "__main__":
    main()
