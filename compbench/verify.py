"""Apply the frozen rules to cached detections (CPU, seconds).

    python -m compbench.verify --split test --model sd15
    python -m compbench.verify --split test              # all models with a cache
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import CONFIGS, DETECTIONS_DIR, VERDICTS_DIR, iter_jsonl, load_json, load_prompts, write_jsonl
from .rules import config_hash, verify


def load_config(path: Path | None = None) -> dict:
    return load_json(path or CONFIGS / "verifier.json")


def verify_cache(det_path: Path, prompts: list[dict], cfg: dict, against: dict[str, str] | None = None) -> list[dict]:
    """Verify each cached image against its own prompt, or against `against[prompt_id]`."""
    by_id = {p["prompt_id"]: p for p in prompts}
    out = []
    for det in iter_jsonl(det_path):
        pid = det["prompt_id"] if against is None else against.get(det["prompt_id"])
        if pid is None:
            continue
        v = verify(det, by_id[pid], cfg)
        v["image_prompt_id"] = det["prompt_id"]
        v["blocked"] = det.get("blocked", False)
        out.append(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.split == "test" and not cfg.get("frozen"):
        print("WARNING: verifier config is not frozen; run calibrate.py on dev labels first (Gate 1).")
    prompts = load_prompts(args.split)
    paths = sorted(DETECTIONS_DIR.glob(f"{args.split}_{args.model or '*'}.jsonl"))
    if not paths:
        raise SystemExit(f"No detection caches for split={args.split} model={args.model}")
    for det_path in paths:
        model = det_path.stem.split("_", 1)[1]
        verdicts = verify_cache(det_path, prompts, cfg)
        out = VERDICTS_DIR / f"{args.split}_{model}.jsonl"
        write_jsonl(out, verdicts)
        counts = {k: sum(v["verdict"] == k for v in verdicts) for k in ("pass", "fail", "uncertain")}
        print(f"{out.name}: {len(verdicts)} verdicts {counts} config {config_hash(cfg)}")


if __name__ == "__main__":
    main()
