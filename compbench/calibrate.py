"""Calibrate verifier thresholds on DEVELOPMENT data only, then freeze (Gate 1, N5).

    python -m compbench.calibrate            # grid search -> configs/verifier.json (frozen)
    python -m compbench.calibrate --dry-run  # report only

Needs dev detection caches (detect.py --split dev [--clip]) and dev labels in
human/labels/dev_*.csv. Objective per skill: 3-class Cohen's kappa against the dev labels;
ties go to the setting closest to the proposal's start values, and for the colour reader to HSV.
"""
from __future__ import annotations

import argparse
import copy
import itertools
from datetime import date

from .common import CONFIGS, DETECTIONS_DIR, MODELS, TABLES_DIR, iter_jsonl, load_json, load_prompts, save_json
from .human import HUMAN_CHOICES, LABELS_DIR, VERIFIER_TO_HUMAN, read_csv
from .rules import config_hash, verify
from .stats import cohen_kappa

TAUS_LOW = (0.15, 0.20, 0.25, 0.30, 0.35)
TAUS_HIGH = (0.30, 0.35, 0.40, 0.45, 0.50)
MARGINS = (0.05, 0.10, 0.15)
PASS_SHARES = (0.30, 0.40, 0.50)
FAIL_SHARES = (0.15, 0.20, 0.25)
START = {"tau_low": 0.25, "tau_high": 0.40, "margin_c": 0.10, "pass_share": 0.40, "fail_share": 0.20}


def dev_labels() -> dict[str, str]:
    """Majority over dev label files; ties broken by the first file alphabetically."""
    votes: dict[str, list[str]] = {}
    for path in sorted(LABELS_DIR.glob("dev_*.csv")):
        for r in read_csv(path):
            if r.get("label"):
                votes.setdefault(r["uid"], []).append(r["label"])
    return {u: max(set(v), key=lambda x: (v.count(x), -v.index(x))) for u, v in votes.items()}


def _distance(params: dict) -> float:
    return sum(abs(params[k] - START[k]) for k in params if k in START)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    base = load_json(CONFIGS / "verifier.json")
    if base.get("frozen"):
        raise SystemExit("configs/verifier.json is already frozen. Tuning ends at Gate 1.")
    labels = dev_labels()
    if not labels:
        raise SystemExit(f"No dev labels in {LABELS_DIR} (dev_*.csv). Label the dev page first.")
    prompts = {p["prompt_id"]: p for p in load_prompts("dev")}
    # Only the main caches: tagged runs (e.g. dev_sdxl_g75) reuse image ids and would double-count.
    dets = [d for m in MODELS for d in iter_jsonl(DETECTIONS_DIR / f"dev_{m}.jsonl")
            if f"{d['model']}:{d['image_id']}" in labels]
    if not dets:
        raise SystemExit("No dev detections matching the labels.")
    has_clip = any(c.get("clip") for d in dets for n in d["nouns"].values() for c in n.get("colour", []))

    def score(cfg: dict, skill: str) -> tuple[float, int]:
        y_v, y_h = [], []
        for d in dets:
            p = prompts[d["prompt_id"]]
            if p["skill"] != skill:
                continue
            y_v.append(VERIFIER_TO_HUMAN[verify(d, p, cfg)["verdict"]])
            y_h.append(labels[f"{d['model']}:{d['image_id']}"])
        return cohen_kappa(y_v, y_h, HUMAN_CHOICES), len(y_v)

    best_cfg = copy.deepcopy(base)
    report: dict = {"n_labelled": len(labels), "n_dev_images": len(dets), "skills": {}}
    for skill in ("counting", "spatial", "colour"):
        grid = []
        extra = {"spatial": [{"margin_c": c} for c in MARGINS],
                 "colour": [{"reader": r, "pass_share": ps, "fail_share": fs}
                            for r in (("hsv", "clip") if has_clip else ("hsv",))
                            for ps in PASS_SHARES for fs in FAIL_SHARES]}.get(skill, [{}])
        for tl, th, ex in itertools.product(TAUS_LOW, TAUS_HIGH, extra):
            if th < tl:
                continue
            cfg = copy.deepcopy(best_cfg)
            cfg["detection"][skill] = {"tau_low": tl, "tau_high": th}
            if "margin_c" in ex:
                cfg["spatial"]["margin_c"] = ex["margin_c"]
            if "reader" in ex:
                cfg["colour"]["reader"] = ex["reader"]
                key = "clip_" if ex["reader"] == "clip" else ""
                cfg["colour"][key + "pass_share"] = ex["pass_share"]
                cfg["colour"][key + "fail_share"] = ex["fail_share"]
            k, n = score(cfg, skill)
            params = {"tau_low": tl, "tau_high": th, **{a: b for a, b in ex.items() if a != "reader"}}
            grid.append((k, ex.get("reader", "hsv") == "hsv", -_distance(params), cfg, params, ex.get("reader")))
        grid.sort(key=lambda g: (round(g[0], 6) if g[0] == g[0] else -9, g[1], g[2]), reverse=True)
        k, _, _, cfg, params, reader = grid[0]
        start_k = score(base, skill)[0]
        best_cfg = cfg
        report["skills"][skill] = {"kappa_dev": k, "kappa_dev_start_values": start_k, "chosen": params,
                                   "reader": reader, "n": score(cfg, skill)[1]}
        if skill == "colour" and has_clip:
            for r in ("hsv", "clip"):
                report["skills"][skill][f"best_kappa_{r}"] = max(g[0] for g in grid if (g[5] or "hsv") == r)
        print(f"{skill:9s} dev kappa {k:.3f} (start values {start_k:.3f}) -> {params}"
              + (f" reader={reader}" if reader else ""))

    best_cfg["frozen"] = True
    best_cfg["version"] = f"frozen-{date.today().isoformat()}"
    report["config_hash"] = config_hash(best_cfg)
    save_json(TABLES_DIR / "calibration.json", report)
    if args.dry_run:
        print("dry run: config not written")
        return
    save_json(CONFIGS / "verifier_start.json", base)
    save_json(CONFIGS / "verifier.json", best_cfg)
    print(f"Frozen config written, hash {report['config_hash']}. Gate 1: do not edit it again.")


if __name__ == "__main__":
    main()
