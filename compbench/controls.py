"""Mandatory negative controls (Section 6.4). Run before any score is believed.

    python -m compbench.controls --split test

  * Mirror consistency : no image passes both its prompt and its mirror (blocks reporting).
  * Prompt shuffle     : accuracy vs. a random other prompt of the same skill <= half the
                         true-prompt accuracy (skills with accuracy > 0.10). Needs the detection
                         cache built with --with-shuffle.
  * Seed spread        : per-seed accuracies vs. the model gap.
  * Real-image check   : see coco_check.py (>= 80% on 60 COCO val images).
"""
from __future__ import annotations

import argparse

import numpy as np

from .common import DETECTIONS_DIR, PROMPTS_DIR, SKILLS, TABLES_DIR, load_json, load_prompts, save_json
from .score import load_verdicts
from .verify import load_config, verify_cache


def mirror_control(split: str, model: str, prompts: list[dict], cfg: dict) -> dict:
    det_path = DETECTIONS_DIR / f"{split}_{model}.jsonl"
    mirror = {p["prompt_id"]: p["mirror_id"] for p in prompts if p.get("mirror_id")}
    own = {v["image_id"]: v["verdict"] for v in load_verdicts(split, model)}
    against = verify_cache(det_path, prompts, cfg, against=mirror)
    double = [v["image_id"] for v in against if v["verdict"] == "pass" and own.get(v["image_id"]) == "pass"]
    return {"checked": len(against), "double_passes": len(double), "examples": double[:20],
            "passed": len(double) == 0}


def shuffle_control(split: str, model: str, prompts: list[dict], cfg: dict) -> dict:
    det_path = DETECTIONS_DIR / f"{split}_{model}.jsonl"
    smap = load_json(PROMPTS_DIR / "shuffle_map.json")[split]
    try:
        shuffled = verify_cache(det_path, prompts, cfg, against=smap)
    except KeyError as e:
        return {"error": f"{e}. Re-run detect.py with --with-shuffle.", "passed": None}
    own = load_verdicts(split, model)
    out = {}
    for s in SKILLS:
        t = [v["verdict"] == "pass" for v in own if v["skill"] == s]
        sh = [v["verdict"] == "pass" for v in shuffled if v["skill"] == s]
        if not t:
            continue
        true_acc, sh_acc = float(np.mean(t)), float(np.mean(sh))
        applicable = true_acc > 0.10
        out[s] = {"true_acc": true_acc, "shuffled_acc": sh_acc, "applicable": applicable,
                  "passed": (sh_acc <= true_acc / 2) if applicable else None}
    out["passed"] = all(v["passed"] is not False for v in out.values() if isinstance(v, dict))
    return out


def seed_spread(split: str) -> dict:
    V = {m: load_verdicts(split, m) for m in ("sd15", "sdxl")}
    out = {}
    for s in SKILLS:
        row = {}
        for m, vs in V.items():
            vs = [v for v in vs if v["skill"] == s]
            if not vs:
                continue
            per = {sd: float(np.mean([v["verdict"] == "pass" for v in vs if v["seed"] == sd]))
                   for sd in sorted({v["seed"] for v in vs})}
            row[m] = {"per_seed": per, "mean": float(np.mean([v["verdict"] == "pass" for v in vs])),
                      "spread": max(per.values()) - min(per.values())}
        if len(row) == 2:
            gap = abs(row["sdxl"]["mean"] - row["sd15"]["mean"])
            spread = max(row["sdxl"]["spread"], row["sd15"]["spread"])
            row["gap"], row["max_spread"] = gap, spread
            row["status"] = "resolved" if gap > spread else "unresolved (seed spread exceeds model gap)"
        out[s] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    args = ap.parse_args()
    cfg = load_config()
    prompts = load_prompts(args.split)
    report: dict = {"split": args.split, "mirror": {}, "shuffle": {}}
    for det_path in sorted(DETECTIONS_DIR.glob(f"{args.split}_*.jsonl")):
        model = det_path.stem.split("_", 1)[1]
        report["mirror"][model] = mirror_control(args.split, model, prompts, cfg)
        report["shuffle"][model] = shuffle_control(args.split, model, prompts, cfg)
    report["seed_spread"] = seed_spread(args.split)
    coco = TABLES_DIR / "coco_check.json"
    if coco.exists():
        report["real_image"] = load_json(coco)
    save_json(TABLES_DIR / f"controls_{args.split}.json", report)

    blocked = False
    for m, r in report["mirror"].items():
        status = "PASS" if r["passed"] else "FAIL — verifier bug, reporting blocked"
        blocked |= not r["passed"]
        print(f"[mirror]  {m}: {r['double_passes']} double passes / {r['checked']}  {status}")
    for m, r in report["shuffle"].items():
        if "error" in r:
            print(f"[shuffle] {m}: {r['error']}")
            continue
        for s in SKILLS:
            if s in r:
                x = r[s]
                print(f"[shuffle] {m}/{s}: true {x['true_acc']:.3f} shuffled {x['shuffled_acc']:.3f} "
                      f"{'n/a (acc<=0.10)' if not x['applicable'] else ('PASS' if x['passed'] else 'FAIL')}")
    for s, r in report["seed_spread"].items():
        if "status" in r:
            print(f"[seeds]   {s}: gap {r['gap']:.3f} vs spread {r['max_spread']:.3f} -> {r['status']}")
    if "real_image" in report:
        ri = report["real_image"]
        print(f"[coco]    match {ri['match_rate']:.3f} ({'PASS' if ri['passed'] else 'FAIL'})")
    else:
        print("[coco]    not run yet: python -m compbench.coco_check")
    if blocked:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
