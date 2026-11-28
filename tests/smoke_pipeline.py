"""End-to-end smoke test of every CPU stage on SYNTHETIC detections (no GPU, no real images).

    python tests/smoke_pipeline.py [workdir]

Builds a throwaway project root, fakes images + detection caches with known model success
rates, then runs verify -> score -> controls -> human sample -> simulated labels -> analyse ->
calibrate (dev) -> pages/audit -> figures. Numbers produced here mean nothing scientifically.
"""
from __future__ import annotations

import csv
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from compbench.colour import hsv_histogram  # noqa: E402

RGB = {"red": (220, 20, 20), "orange": (255, 140, 0), "yellow": (240, 220, 30), "green": (30, 180, 40),
       "blue": (30, 60, 220), "purple": (140, 40, 200), "white": (245, 245, 245), "black": (60, 60, 60)}
P_SUCCESS = {"sd15": {"counting": 0.35, "colour": 0.10, "spatial": 0.08},
             "sdxl": {"counting": 0.40, "colour": 0.30, "spatial": 0.20}}


def hist(colour):
    img = np.tile(np.array(RGB[colour], np.uint8), (12, 12, 1))
    return hsv_histogram(img, np.ones((12, 12), bool))


def rand_box(rng, W, cx=None, cy=None, s=None):
    s = s or rng.uniform(60, 120)
    cx = cx if cx is not None else rng.uniform(s, W - s)
    cy = cy if cy is not None else rng.uniform(s, W - s)
    return [cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2]


def entry(boxes, rng, colours=None):
    dets = [{"box": [round(v, 1) for v in b], "score": round(float(rng.uniform(0.42, 0.9)), 3)} for b in boxes]
    dets.sort(key=lambda d: -d["score"])
    col = []
    if colours:
        for i, _ in enumerate(dets[:3]):
            h = hist(colours[i % len(colours)])
            col.append({"raw_index": i, "mask_frac": 0.6, "hist_mask": h, "hist_center": h, "clip": None})
    return {"dets": dets, "colour": col}


def fake_nouns(p, success, rng, W):
    out = {}
    if p["skill"] == "counting":
        o = p["objects"][0]
        n = o["count"] if success else max(0, o["count"] + rng.choice([-1, 1, 2]))
        xs = np.linspace(80, W - 80, max(n, 1))
        out[o["name"]] = entry([rand_box(rng, W, cx=x, s=50) for x in xs[:n]], rng)
    elif p["skill"] == "colour":
        a, b = p["objects"]
        ca, cb = (a["colour"], b["colour"]) if success else (b["colour"], a["colour"])
        out[a["name"]] = entry([[20, 20, 200, 200]], rng, [ca])
        out[b["name"]] = entry([[300, 300, 480, 480]], rng, [cb])
    else:
        A, B = p["objects"]
        rel = p["relation"]["type"]
        good = {"left of": ((120, 256), (390, 256)), "right of": ((390, 256), (120, 256)),
                "above": ((256, 120), (256, 390)), "below": ((256, 390), (256, 120))}[rel]
        ca, cb = good if success else good[::-1]
        out[A["name"]] = entry([rand_box(rng, W, *ca, s=90)], rng)
        out[B["name"]] = entry([rand_box(rng, W, *cb, s=90)], rng)
    return out


def build_world(root: Path) -> None:
    from PIL import Image
    shutil.copytree(REPO / "data" / "prompts", root / "data" / "prompts")
    shutil.copytree(REPO / "configs", root / "configs")
    # run the whole pipeline from the start values, independent of the frozen repo config
    shutil.copy(REPO / "configs" / "verifier.start.json", root / "configs" / "verifier.json")
    smap = json.loads((root / "data/prompts/shuffle_map.json").read_text())
    rng = random.Random(0)
    W = 512
    tiny = Image.new("RGB", (W, W), (128, 128, 128))
    for split in ("test", "dev"):
        prompts = [json.loads(l) for l in (root / f"data/prompts/{split}.jsonl").read_text().splitlines()]
        by = {p["prompt_id"]: p for p in prompts}
        for m in ("sd15", "sdxl"):
            img_dir = root / "data/images" / split / m
            img_dir.mkdir(parents=True)
            dets, log = [], []
            for p in prompts:
                for s in range(4):
                    iid = f"{p['prompt_id']}_s{s}"
                    tiny.save(img_dir / f"{iid}.png")
                    nouns = fake_nouns(p, rng.random() < P_SUCCESS[m][p["skill"]], rng, W)
                    q = by[smap[split][p["prompt_id"]]]
                    for k, v in fake_nouns(q, False, rng, W).items():
                        nouns.setdefault(k, v)
                    dets.append({"image_id": iid, "prompt_id": p["prompt_id"], "model": m, "seed": s,
                                 "split": split, "width": W, "height": W, "blocked": False, "nouns": nouns})
                    log.append({"image_id": iid, "prompt_id": p["prompt_id"], "seed": s, "sha256": "x"})
            (root / "data/detections").mkdir(parents=True, exist_ok=True)
            (root / f"data/detections/{split}_{m}.jsonl").write_text("\n".join(json.dumps(d) for d in dets) + "\n")
            (img_dir / "generation_log.jsonl").write_text("\n".join(json.dumps(d) for d in log) + "\n")


def run(root: Path, *args: str) -> str:
    env = dict(os.environ, COMPBENCH_ROOT=str(root), PYTHONPATH=str(REPO), PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-m", *args], cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(f"$ python -m {' '.join(args)}  -> exit {r.returncode}")
    out = (r.stdout + r.stderr).strip()
    if out:
        print("   " + out.replace("\n", "\n   ")[:3000])
    if r.returncode != 0:
        raise SystemExit(f"FAILED: {' '.join(args)}")
    return r.stdout


def simulate_labels(root: Path, split: str) -> None:
    """Annotators who mostly agree with the verifier (synthetic)."""
    rng = random.Random(1)
    lab = root / "human" / "labels"
    lab.mkdir(parents=True, exist_ok=True)
    flip = lambda v: v if rng.random() > 0.1 else rng.choice(["pass", "fail", "cannot tell"])
    to_h = {"pass": "pass", "fail": "fail", "uncertain": "cannot tell"}
    if split == "test":
        rows = list(csv.DictReader(open(root / "human/validation_sample.csv", encoding="utf-8")))
        truth = {r["uid"]: to_h[r["verifier"]] for r in rows}
        A = {u: flip(t) for u, t in truth.items()}
        B = {u: flip(t) for u, t in truth.items()}
        for name, L in (("test_A.csv", A), ("test_B.csv", B),
                        ("adjudicated.csv", {u: truth[u] for u in truth if A[u] != B[u]})):
            with open(lab / name, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["uid", "label", "note", "annotator", "time"])
                for u, l in L.items():
                    w.writerow([u, l, "", name[:6], ""])
    else:
        rows = []
        for m in ("sd15", "sdxl"):
            for l in (root / f"results/verdicts/dev_{m}.jsonl").read_text().splitlines():
                v = json.loads(l)
                rows.append((f"{m}:{v['image_id']}", flip(to_h[v["verdict"]])))
        with open(lab / "dev_A.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["uid", "label", "note", "annotator", "time"])
            w.writerows([(u, l, "", "A", "") for u, l in rows])


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="compbench_smoke_"))
    if root.exists() and any(root.iterdir()):
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    print(f"Synthetic project root: {root}")
    build_world(root)
    run(root, "compbench.prompts", "--check")
    run(root, "compbench.verify", "--split", "dev")
    simulate_labels(root, "dev")
    run(root, "compbench.calibrate")
    run(root, "compbench.verify", "--split", "test")
    run(root, "compbench.score", "--split", "test")
    run(root, "compbench.controls", "--split", "test")
    run(root, "compbench.human", "sample")
    run(root, "compbench.human", "pages")
    run(root, "compbench.human", "pages", "--split", "dev")
    simulate_labels(root, "test")
    run(root, "compbench.human", "adjudicate")
    run(root, "compbench.human", "taxonomy")
    run(root, "compbench.human", "audit")
    run(root, "compbench.human", "analyse")
    try:
        import matplotlib  # noqa: F401
        run(root, "compbench.figures")
    except ImportError:
        print("matplotlib not installed: figures stage skipped")
    print(f"\nSMOKE TEST PASSED. Outputs under {root}")


if __name__ == "__main__":
    main()
