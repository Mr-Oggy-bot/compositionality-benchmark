"""Real-image check (Section 6.4): on 60 COCO val2017 images with known annotations the
counting and spatial verdicts must match >= 80%. Errors here are pure verifier errors.

    python -m compbench.coco_check build --ann path/to/instances_val2017.json   # select + download
    python -m compbench.coco_check detect                                      # GPU
    python -m compbench.coco_check score                                       # CPU

Selection (seeded, deterministic):
  * 30 counting items: a class with 2-5 non-crowd instances, every one >= 1% of the image
    area (so no tiny instance a human would skip). Half the items ask for the
    true count (expected pass), half for true count +/- 1 (expected fail).
  * 30 spatial items: two different classes with exactly one instance each (>= 2% area),
    whose GT boxes satisfy a relation with a clear margin (2x the verifier margin). Half ask
    the true relation (expected pass), half the opposite (expected fail).
"""
from __future__ import annotations

import argparse
import random
import urllib.request
from collections import Counter, defaultdict

from .common import DATA, DETECTIONS_DIR, TABLES_DIR, iter_jsonl, load_json, read_jsonl, save_json, write_jsonl
from .rules import relation_holds, verify
from .verify import load_config

COCO_DIR = DATA / "coco_check"
WORDS = ["zero", "one", "two", "three", "four", "five", "six"]


def build(ann_path: str, seed: int = 60) -> None:
    rng = random.Random(seed)
    ann = load_json(ann_path)
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    imgs = {i["id"]: i for i in ann["images"]}
    per_img: dict[int, list[dict]] = defaultdict(list)
    for a in ann["annotations"]:
        per_img[a["image_id"]].append(a)
    banned = {"person", "orange", "skis", "scissors", "tie", "sports ball"}

    count_cands, spatial_cands = [], []
    for iid, anns in per_img.items():
        im = imgs[iid]
        A = im["width"] * im["height"]
        if any(a["iscrowd"] for a in anns):
            continue
        by_cat: dict[str, list[dict]] = defaultdict(list)
        for a in anns:
            by_cat[cats[a["category_id"]]].append(a)
        for name, lst in by_cat.items():
            if name in banned:
                continue
            fr = [a["area"] / A for a in lst]
            if 2 <= len(lst) <= 5 and min(fr) >= 0.01:
                count_cands.append((iid, name, len(lst)))
        singles = [(n, l[0]) for n, l in by_cat.items() if len(l) == 1 and n not in banned
                   and l[0]["area"] / A >= 0.02]
        for (na, a), (nb, b) in [(x, y) for i, x in enumerate(singles) for y in singles[i + 1:]]:
            def norm(bb):
                x, y, w, h = bb
                return ((x + w / 2) / im["width"], (y + h / 2) / im["height"], w / im["width"], h / im["height"])
            ba, bb_ = norm(a["bbox"]), norm(b["bbox"])
            for rel in ("left of", "above"):
                if relation_holds(rel, ba, bb_, 0.2) == "yes":
                    spatial_cands.append((iid, na, nb, rel))
                elif relation_holds(rel, ba, bb_, 0.2) == "opposite":
                    spatial_cands.append((iid, nb, na, rel))

    rng.shuffle(count_cands)
    rng.shuffle(spatial_cands)
    items, used = [], set()
    for iid, name, n in count_cands:
        if len([i for i in items if i["skill"] == "counting"]) >= 30:
            break
        if iid in used:
            continue
        used.add(iid)
        k = len([i for i in items if i["skill"] == "counting"])
        ask = n if k % 2 == 0 else (n + 1 if n < 5 else n - 1)
        items.append({"skill": "counting", "image_coco_id": iid, "objects": [{"name": name, "count": ask, "colour": None}],
                      "relation": None, "true_count": n, "expected": "pass" if ask == n else "fail"})
    for iid, a, b, rel in spatial_cands:
        if len([i for i in items if i["skill"] == "spatial"]) >= 30:
            break
        if iid in used:
            continue
        used.add(iid)
        k = len([i for i in items if i["skill"] == "spatial"])
        ask = rel if k % 2 == 0 else {"left of": "right of", "above": "below"}[rel]
        items.append({"skill": "spatial", "image_coco_id": iid,
                      "objects": [{"name": a, "count": 1, "colour": None}, {"name": b, "count": 1, "colour": None}],
                      "relation": {"type": ask, "subject": 0, "object": 1}, "true_relation": rel,
                      "expected": "pass" if ask == rel else "fail"})
    COCO_DIR.mkdir(parents=True, exist_ok=True)
    for k, it in enumerate(items):
        it["prompt_id"] = f"coco_{k:02d}"
        it["difficulty"] = {}
        im = imgs[it["image_coco_id"]]
        it["file"] = im["file_name"]
        dst = COCO_DIR / im["file_name"]
        if not dst.exists():
            urllib.request.urlretrieve(im["coco_url"], dst)
    write_jsonl(COCO_DIR / "items.jsonl", items)
    print(f"{len(items)} COCO check items: {Counter(i['skill'] for i in items)}")


def detect() -> None:
    from PIL import Image
    from .common import append_jsonl
    from .detect import Detector
    items = read_jsonl(COCO_DIR / "items.jsonl")
    out = DETECTIONS_DIR / "coco_check.jsonl"
    done = {r["prompt_id"] for r in iter_jsonl(out)}
    det = Detector(use_sam=False)
    for it in items:
        if it["prompt_id"] in done:
            continue
        img = Image.open(COCO_DIR / it["file"]).convert("RGB")
        append_jsonl(out, {"image_id": it["prompt_id"], "prompt_id": it["prompt_id"], "model": "coco", "seed": 0,
                           "split": "coco", "width": img.size[0], "height": img.size[1],
                           "nouns": det.run(img, [o["name"] for o in it["objects"]], set())})


def score() -> dict:
    cfg = load_config()
    items = {i["prompt_id"]: i for i in read_jsonl(COCO_DIR / "items.jsonl")}
    rows = []
    for det in iter_jsonl(DETECTIONS_DIR / "coco_check.jsonl"):
        it = items[det["prompt_id"]]
        v = verify(det, it, cfg)
        rows.append({"prompt_id": it["prompt_id"], "skill": it["skill"], "expected": it["expected"],
                     "verdict": v["verdict"], "reason": v["reason"], "match": v["verdict"] == it["expected"]})
    by = defaultdict(list)
    for r in rows:
        by[r["skill"]].append(r["match"])
    res = {"n": len(rows), "match_rate": sum(r["match"] for r in rows) / max(1, len(rows)),
           "by_skill": {s: sum(m) / len(m) for s, m in by.items()},
           "uncertain": sum(r["verdict"] == "uncertain" for r in rows), "rows": rows}
    res["passed"] = res["match_rate"] >= 0.80
    save_json(TABLES_DIR / "coco_check.json", res)
    print(f"COCO real-image check: {res['match_rate']:.3f} match ({res['by_skill']}) -> "
          f"{'PASS' if res['passed'] else 'FAIL'}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["build", "detect", "score"])
    ap.add_argument("--ann", help="instances_val2017.json (for build)")
    args = ap.parse_args()
    if args.action == "build":
        if not args.ann:
            raise SystemExit("--ann required")
        build(args.ann)
    elif args.action == "detect":
        detect()
    else:
        score()


if __name__ == "__main__":
    main()
