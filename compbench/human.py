"""Human validation of the verifier (Section 6.3) and the error taxonomy.

    python -m compbench.human sample                 # draw the 100 test images (before labelling!)
    python -m compbench.human pages                  # blind labelling page -> human/label_test.html
    python -m compbench.human pages --split dev      # dev labelling page (240 images, calibration)
    python -m compbench.human adjudicate             # page with only the A/B disagreements
    python -m compbench.human taxonomy               # page with verifier-vs-reference disagreements
    python -m compbench.human audit                  # 5% visual audit page (verdicts + boxes shown)
    python -m compbench.human analyse                # kappa, confusion, differential error, H5

Label CSVs exported from the pages go in human/labels/:
    test_A.csv, test_B.csv  (two blind annotators)   adjudicated.csv (third person)
    taxonomy.csv (cause per disagreement)            dev_*.csv (dev labels)
uid = "<model>:<image_id>".
"""
from __future__ import annotations

import argparse
import csv
import html
import random
from collections import Counter, defaultdict

import numpy as np

from .annotate_page import write_page
from .common import (HUMAN_DIR, MODELS, SKILLS, TABLES_DIR, load_json, load_prompts, save_json)
from .score import load_verdicts
from .stats import confusion, kappa_with_ci, prf

LABELS_DIR = HUMAN_DIR / "labels"
HUMAN_CHOICES = ["pass", "fail", "cannot tell"]
VERIFIER_TO_HUMAN = {"pass": "pass", "fail": "fail", "uncertain": "cannot tell"}
CAUSES = ["detector miss", "hallucination", "merge/duplicate", "mask error", "colour misread",
          "geometric ambiguity", "genuine human ambiguity"]
STRATUM_SIZES = [17, 17, 17, 17, 16, 16]
VERDICT_SHARES = {"pass": 0.4, "fail": 0.4, "uncertain": 0.2}
GUIDE = ("Judge ONLY whether the image satisfies the prompt. Counting: exactly N clearly visible "
         "instances. Colour: each named object is predominantly its named colour. Spatial: from the "
         "viewer's frame, centre of A vs centre of B in the 2-D image. Use 'cannot tell' only when the "
         "image genuinely does not decide it. Full guideline: human/GUIDELINES.md")


def uid(v: dict) -> str:
    return f"{v['model']}:{v['image_id']}"


def _rel_src(split: str, model: str, image_id: str) -> str:
    return f"../data/images/{split}/{model}/{image_id}.png"


def allocate(n: int, shares: dict[str, float], available: dict[str, int]) -> dict[str, int]:
    """Largest-remainder allocation of n across verdict classes, capped by availability;
    any shortfall is redistributed to classes that still have images."""
    raw = {k: n * s for k, s in shares.items()}
    alloc = {k: int(np.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: -(raw[k] - alloc[k]))[: n - sum(alloc.values())]:
        alloc[k] += 1
    alloc = {k: min(v, available.get(k, 0)) for k, v in alloc.items()}
    while sum(alloc.values()) < n and any(alloc[k] < available.get(k, 0) for k in alloc):
        k = max((k for k in alloc if alloc[k] < available.get(k, 0)),
                key=lambda k: (shares[k], available[k] - alloc[k]))
        alloc[k] += 1
    return alloc


def sample(seed: int = 2026) -> list[dict]:
    rng = random.Random(seed)
    out_path = HUMAN_DIR / "validation_sample.csv"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists: the sample is drawn once, before labelling.")
    strata = [(m, s) for m in MODELS for s in SKILLS]
    V = {m: load_verdicts("test", m) for m in MODELS}
    prompts = {p["prompt_id"]: p for p in load_prompts("test")}
    rows = []
    for (m, s), n in zip(strata, STRATUM_SIZES):
        pool = [v for v in V[m] if v["skill"] == s]
        by_v = defaultdict(list)
        for v in pool:
            by_v[v["verdict"]].append(v)
        alloc = allocate(n, VERDICT_SHARES, {k: len(x) for k, x in by_v.items()})
        for verdict, k in alloc.items():
            chosen = rng.sample(sorted(by_v[verdict], key=uid), k)
            N = len(by_v[verdict])
            for v in chosen:
                rows.append({"uid": uid(v), "model": m, "skill": s, "image_id": v["image_id"],
                             "prompt_id": v["prompt_id"], "prompt": prompts[v["prompt_id"]]["prompt"],
                             "verifier": v["verdict"], "cell_N": N, "cell_n": k, "ht_weight": N / k})
    rng.shuffle(rows)
    HUMAN_DIR.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Sampled {len(rows)} images -> {out_path}")
    print(Counter((r["model"], r["skill"], r["verifier"]) for r in rows))
    return rows


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_labels(name: str) -> dict[str, str]:
    path = LABELS_DIR / name
    if not path.exists():
        return {}
    return {r["uid"]: r["label"] for r in read_csv(path) if r.get("label")}


# --------------------------------------------------------------------- pages
def pages(split: str) -> None:
    prompts = {p["prompt_id"]: p for p in load_prompts(split)}
    if split == "test":
        rows = read_csv(HUMAN_DIR / "validation_sample.csv")
        items = [{"id": r["uid"], "src": _rel_src("test", r["model"], r["image_id"]), "prompt": r["prompt"]}
                 for r in rows]
    else:
        items = []
        for m in MODELS:
            for v in load_verdicts("dev", m):
                items.append({"id": uid(v), "src": _rel_src("dev", m, v["image_id"]),
                              "prompt": prompts[v["prompt_id"]]["prompt"]})
        random.Random(5).shuffle(items)   # model order hidden
    path = HUMAN_DIR / f"label_{split}.html"
    write_page(path, f"Blind labelling — {split}", f"label_{split}", items, HUMAN_CHOICES, GUIDE)
    print(f"{len(items)} items -> {path}  (export CSVs to {LABELS_DIR})")


def _boxes(v: dict) -> list[dict]:
    cols = ["#e8590c", "#1c7ed6", "#2f9e44"]
    out = []
    for k, (noun, dets) in enumerate(v.get("detections", {}).items()):
        for d in dets:
            out.append({"box": d["box"], "confident": d["confident"], "color": cols[k % 3],
                        "label": f"{noun} {d['score']:.2f}"})
    return out


def _size(v: dict) -> tuple[int, int]:
    from PIL import Image
    from .common import image_path
    with Image.open(image_path(v["split"], v["model"], v["prompt_id"], v["seed"])) as im:
        return im.size


def adjudicate() -> None:
    rows = read_csv(HUMAN_DIR / "validation_sample.csv")
    A, B = read_labels("test_A.csv"), read_labels("test_B.csv")
    items = [{"id": r["uid"], "src": _rel_src("test", r["model"], r["image_id"]), "prompt": r["prompt"],
              "info": f"Annotator A: <b>{html.escape(A[r['uid']])}</b><br>Annotator B: <b>{html.escape(B[r['uid']])}</b>"}
             for r in rows if r["uid"] in A and r["uid"] in B and A[r["uid"]] != B[r["uid"]]]
    write_page(HUMAN_DIR / "adjudicate.html", "Adjudication", "adjudicated", items, HUMAN_CHOICES, GUIDE)
    print(f"{len(items)} disagreements -> human/adjudicate.html (export as labels/adjudicated.csv)")


def annotators(name: str) -> list[str]:
    path = LABELS_DIR / name
    return sorted({r.get("annotator", "") for r in read_csv(path)}) if path.exists() else []


def reference_labels() -> dict[str, str]:
    A, B, C = read_labels("test_A.csv"), read_labels("test_B.csv"), read_labels("adjudicated.csv")
    if A and not B:
        # Single-annotator mode: the one annotator's labels are the reference. Inter-annotator
        # agreement cannot be computed and is reported as unavailable, never imputed.
        return dict(A)
    ref = {}
    for u in set(A) & set(B):
        if A[u] == B[u]:
            ref[u] = A[u]
        elif u in C:
            ref[u] = C[u]
    return ref


def taxonomy_page() -> None:
    rows = read_csv(HUMAN_DIR / "validation_sample.csv")
    ref = reference_labels()
    V = {uid(v): v for m in MODELS for v in load_verdicts("test", m)}
    items = []
    for r in rows:
        u = r["uid"]
        if u not in ref or VERIFIER_TO_HUMAN[V[u]["verdict"]] == ref[u]:
            continue
        v = V[u]
        w, h = _size(v)
        items.append({"id": u, "src": _rel_src("test", r["model"], r["image_id"]), "prompt": r["prompt"],
                      "boxes": _boxes(v), "w": w, "h": h,
                      "info": f"Reference: <b>{ref[u]}</b> · Verifier: <b>{v['verdict']}</b><br>"
                              f"{html.escape(v['reason'])}"})
    write_page(HUMAN_DIR / "taxonomy.html", "Disagreement causes", "taxonomy", items, CAUSES,
               "Pick the single main cause of the verifier-vs-reference disagreement.")
    print(f"{len(items)} disagreements -> human/taxonomy.html (export as labels/taxonomy.csv)")


def audit(frac: float = 0.05, seed: int = 99) -> None:
    rng = random.Random(seed)
    prompts = {p["prompt_id"]: p for p in load_prompts("test")}
    allv = [v for m in MODELS for v in load_verdicts("test", m)]
    pick = rng.sample(allv, max(1, int(round(frac * len(allv)))))
    items = []
    for v in pick:
        w, h = _size(v)
        items.append({"id": uid(v), "src": _rel_src("test", v["model"], v["image_id"]),
                      "prompt": prompts[v["prompt_id"]]["prompt"], "boxes": _boxes(v), "w": w, "h": h,
                      "info": f"Verifier: <b>{v['verdict']}</b><br>{html.escape(v['reason'])}"})
    write_page(HUMAN_DIR / "audit.html", "5% visual audit", "audit", items,
               ["verdict looks right", "verdict looks wrong", "unsure"], "Visual sanity check of verdicts and boxes.")
    print(f"{len(items)} images -> human/audit.html")


# --------------------------------------------------------------------- analysis
def _agreement(ver: list[str], ref: list[str]) -> dict:
    ver3 = [VERIFIER_TO_HUMAN[x] for x in ver]
    k3 = kappa_with_ci(ver3, ref, HUMAN_CHOICES)
    vb = ["pass" if x == "pass" else "not" for x in ver]
    rb = ["pass" if x == "pass" else "not" for x in ref]
    k2 = kappa_with_ci(vb, rb, ["pass", "not"])
    p = prf(rb, vb)
    ref_fail = [i for i, r in enumerate(ref) if r == "fail"]
    ref_pass = [i for i, r in enumerate(ref) if r == "pass"]
    return {
        "n": len(ref), "po": k3["po"], "kappa": k3["kappa"], "kappa_lo": k3["kappa_lo"], "kappa_hi": k3["kappa_hi"],
        "kappa_binary": k2["kappa"], "kappa_binary_lo": k2["kappa_lo"], "kappa_binary_hi": k2["kappa_hi"],
        "prevalence_pass": float(np.mean([r == "pass" for r in ref])) if ref else float("nan"),
        "precision_pass": p["precision"], "recall_pass": p["recall"], "f1_pass": p["f1"],
        "false_pass_rate": float(np.mean([ver[i] == "pass" for i in ref_fail])) if ref_fail else float("nan"),
        "false_fail_rate": float(np.mean([ver[i] == "fail" for i in ref_pass])) if ref_pass else float("nan"),
        "n_ref_fail": len(ref_fail), "n_ref_pass": len(ref_pass),
        "confusion": confusion(ref, ver3, HUMAN_CHOICES).tolist(),
    }


def corrected_accuracy(rows: list[dict], ref: dict[str, str], n_boot: int = 2000, seed: int = 3) -> dict:
    """Horvitz-Thompson estimate of the *human* pass rate per model x skill (cannot tell = not pass),
    and of the SDXL - SD-1.5 gap, with a bootstrap within sampling cells."""
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["uid"] in ref:
            cells[(r["model"], r["skill"], r["verifier"])].append(r)
    rng = np.random.default_rng(seed)

    def estimate(draw: bool) -> dict:
        tot = defaultdict(float)
        cnt = defaultdict(float)
        for (m, s, vv), rs in cells.items():
            N = float(rs[0]["cell_N"])
            y = np.array([ref[r["uid"]] == "pass" for r in rs], float)
            if draw:
                y = y[rng.integers(0, len(y), len(y))]
            tot[(m, s)] += N * y.mean()
            cnt[(m, s)] += N
        return {k: tot[k] / cnt[k] for k in tot}

    point = estimate(False)
    boots = [estimate(True) for _ in range(n_boot)]
    out = {}
    for s in SKILLS:
        if ("sdxl", s) in point and ("sd15", s) in point:
            d = point[("sdxl", s)] - point[("sd15", s)]
            dist = np.array([b[("sdxl", s)] - b[("sd15", s)] for b in boots])
            lo, hi = np.quantile(dist, [0.025, 0.975])
            out[s] = {"human_acc_sdxl": point[("sdxl", s)], "human_acc_sd15": point[("sd15", s)],
                      "human_delta": d, "lo": float(lo), "hi": float(hi)}
    return out


def analyse() -> dict:
    from scipy.stats import fisher_exact
    rows = read_csv(HUMAN_DIR / "validation_sample.csv")
    A, B = read_labels("test_A.csv"), read_labels("test_B.csv")
    ref = reference_labels()
    if not ref:
        raise SystemExit("No reference labels yet (need labels/test_A.csv, test_B.csv, adjudicated.csv).")
    single = bool(A) and not B
    res: dict = {"n_sample": len(rows), "n_reference": len(ref), "per_skill": {}, "per_model_skill": {},
                 "inter_annotator": {}, "differential": {},
                 "reference_source": {"mode": "single annotator" if single else "two annotators + adjudication",
                                      "annotators_A": annotators("test_A.csv"),
                                      "annotators_B": annotators("test_B.csv")}}
    if single:
        print(f"Single-annotator mode: reference = test_A.csv (annotator {annotators('test_A.csv')}); "
              "inter-annotator kappa unavailable.")

    for s in SKILLS:
        rs = [r for r in rows if r["skill"] == s and r["uid"] in ref]
        res["per_skill"][s] = _agreement([r["verifier"] for r in rs], [ref[r["uid"]] for r in rs])
        both = [r for r in rows if r["skill"] == s and r["uid"] in A and r["uid"] in B]
        res["inter_annotator"][s] = (kappa_with_ci([A[r["uid"]] for r in both], [B[r["uid"]] for r in both],
                                                   HUMAN_CHOICES) if both else None)
        for m in MODELS:
            rm = [r for r in rs if r["model"] == m]
            res["per_model_skill"].setdefault(m, {})[s] = _agreement([r["verifier"] for r in rm],
                                                                     [ref[r["uid"]] for r in rm])
        # differential error: does the false-pass / false-fail rate differ between models?
        d = {}
        for kind, ref_cls, ver_cls in (("false_pass", "fail", "pass"), ("false_fail", "pass", "fail")):
            table = []
            for m in MODELS:
                sub = [r for r in rs if r["model"] == m and ref[r["uid"]] == ref_cls]
                e = sum(r["verifier"] == ver_cls for r in sub)
                table.append([e, len(sub) - e])
            p = fisher_exact(table)[1] if all(sum(t) for t in table) else float("nan")
            d[kind] = {"sd15": table[0], "sdxl": table[1], "fisher_p": p}
        res["differential"][s] = d

    allr = [r for r in rows if r["uid"] in ref]
    res["overall"] = _agreement([r["verifier"] for r in allr], [ref[r["uid"]] for r in allr])
    both = [r for r in rows if r["uid"] in A and r["uid"] in B]
    res["inter_annotator"]["overall"] = (kappa_with_ci([A[r["uid"]] for r in both], [B[r["uid"]] for r in both],
                                                       HUMAN_CHOICES) if both else None)

    # ranking reversal check: verifier gap vs human (HT-corrected) gap
    summ_path = TABLES_DIR / "test_summary.json"
    corr = corrected_accuracy(rows, ref)
    if summ_path.exists():
        summ = load_json(summ_path)
        for s, c in corr.items():
            pr = summ.get("paired", {}).get(s, {})
            vd = pr.get("delta")
            c["verifier_delta"] = vd
            if vd is None:
                continue
            verifier_significant = not (pr["lo"] <= 0 <= pr["hi"])
            same_sign = np.sign(vd) == np.sign(c["human_delta"]) or abs(c["human_delta"]) < 1e-9
            c["ranking_robust"] = bool(same_sign and not (verifier_significant and c["lo"] <= 0 <= c["hi"]))
            c["note"] = ("ranking agrees" if c["ranking_robust"] else
                         ("ranking REVERSED by human reference" if not same_sign else
                          "human-corrected gap not distinguishable from 0"))
    res["ranking_check"] = corr

    # H5
    ks = {s: res["per_skill"][s]["kappa"] for s in SKILLS}
    all_ok = all(k >= 0.60 for k in ks.values())
    colour_lowest = min(ks, key=ks.get) == "colour"
    res["H5"] = {"kappa_per_skill": ks, "all_at_least_0.60": all_ok, "colour_lowest": colour_lowest,
                 "call": "supported" if (all_ok and colour_lowest) else "not supported",
                 "not_reliably_measurable": [s for s, k in ks.items() if k < 0.60]}

    # taxonomy
    tax = read_labels("taxonomy.csv")
    V = {uid(v): v for m in MODELS for v in load_verdicts("test", m)}
    taxo = defaultdict(Counter)
    for r in allr:
        u = r["uid"]
        key = f"{r['model']}/{r['skill']}"
        ver = VERIFIER_TO_HUMAN[V[u]["verdict"]] if u in V else VERIFIER_TO_HUMAN[r["verifier"]]
        if ver == ref[u]:
            taxo[key]["generation failure (verifier correct)" if ref[u] == "fail" else
                      ("correct pass" if ref[u] == "pass" else "both unsure")] += 1
        else:
            taxo[key][tax.get(u, "unassigned")] += 1
    res["taxonomy"] = {k: dict(v) for k, v in taxo.items()}

    save_json(TABLES_DIR / "human_validation.json", res)
    _print(res)
    return res


def _print(res: dict) -> None:
    f = lambda x: "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"
    print(f"Reference labels: {res['n_reference']}/{res['n_sample']}")
    print("skill     n   p_o   kappa [95% CI]       kappa_bin  prev   FP-rate FF-rate  IAA kappa")
    for s in SKILLS:
        a, ia = res["per_skill"][s], res["inter_annotator"][s]
        print(f"{s:8s} {a['n']:3d}  {f(a['po'])}  {f(a['kappa'])} [{f(a['kappa_lo'])}, {f(a['kappa_hi'])}]"
              f"   {f(a['kappa_binary'])}      {f(a['prevalence_pass'])}   {f(a['false_pass_rate'])}    "
              f"{f(a['false_fail_rate'])}     {f(ia['kappa']) if ia else 'n/a'}")
    print("H5:", res["H5"]["call"], res["H5"]["kappa_per_skill"])
    for s, c in res["ranking_check"].items():
        print(f"ranking {s}: human-corrected delta {f(c['human_delta'])} [{f(c['lo'])}, {f(c['hi'])}]"
              f" vs verifier {f(c.get('verifier_delta'))} -> {c.get('note', '')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["sample", "pages", "adjudicate", "taxonomy", "audit", "analyse"])
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    args = ap.parse_args()
    {"sample": sample, "pages": lambda: pages(args.split), "adjudicate": adjudicate,
     "taxonomy": taxonomy_page, "audit": audit, "analyse": analyse}[args.action]()


if __name__ == "__main__":
    main()
