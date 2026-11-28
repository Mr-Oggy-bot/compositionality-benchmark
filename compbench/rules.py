"""Skill rules: cached detections + prompt ground truth -> pass / fail / uncertain + reason.

Deterministic and CPU-only. The detection cache record for one image looks like:

    {"image_id", "prompt_id", "model", "seed", "split", "width", "height",
     "nouns": {"banana": {"dets": [{"box": [x0,y0,x1,y1], "score": s}, ...],
                          "colour": [{"raw_index": i, "mask_frac": f,
                                      "hist_mask": [[bin, n], ...], "hist_center": [...],
                                      "clip": {"red": p, ...} | null}, ...]}}}
"""
from __future__ import annotations

from .boxes import clean_detections, iou, normalise
from .colour import judge_object_colour, shares_from_histogram
from .common import sha256_json

PASS, FAIL, UNC = "pass", "fail", "uncertain"


def config_hash(cfg: dict) -> str:
    return sha256_json({k: v for k, v in cfg.items() if not k.startswith("_")})[:16]


def _objects(det: dict, noun: str, tau_low: float, tau_high: float, det_cfg: dict):
    entry = det["nouns"].get(noun)
    if entry is None:
        raise KeyError(f"noun '{noun}' not in detection cache for {det['image_id']}")
    clean = clean_detections(entry["dets"], tau_low, det_cfg)
    for d in clean:
        d["confident"] = d["score"] >= tau_high
    return clean, entry


def _resolve_shared(lists: dict[str, list[dict]], thr: float | None) -> tuple[dict[str, list[dict]], list[str]]:
    """One region cannot be two different objects. GroundingDINO, asked for an object that is
    absent, often boxes another salient object instead (e.g. "a bench." -> the bicycle). When
    boxes of *different* nouns overlap with IoU > thr, the region goes to the higher-scoring
    noun and is removed from the other; that noun falls back to its next box or is missing."""
    if thr is None or len(lists) < 2:
        return lists, []
    order = sorted(((d["score"], name, k) for name, ds in lists.items() for k, d in enumerate(ds)),
                   key=lambda t: (-t[0], t[1], t[2]))
    kept: dict[str, list[dict]] = {name: [] for name in lists}
    flags: list[str] = []
    for _, name, k in order:
        d = lists[name][k]
        owner = next((o for o, ks in kept.items() if o != name
                      and any(iou(d["box"], x["box"]) > thr for x in ks)), None)
        if owner is None:
            kept[name].append(d)
        else:
            flags.append(f"{name}_box_claimed_by_{owner}")
    for name in kept:                       # keep score order within each noun
        kept[name].sort(key=lambda d: -d["score"])
    return kept, sorted(set(flags))


def _slim(dets: list[dict]) -> list[dict]:
    return [{"box": [round(v, 1) for v in d["box"]], "score": round(d["score"], 4),
             "confident": d["confident"]} for d in dets]


# --------------------------------------------------------------------- counting
def verify_counting(det: dict, prompt: dict, cfg: dict) -> dict:
    t = cfg["detection"]["counting"]
    obj = prompt["objects"][0]
    n_req = obj["count"]
    dets, _ = _objects(det, obj["name"], t["tau_low"], t["tau_high"], cfg["detection"])
    n_hi = sum(d["confident"] for d in dets)
    n_lo = len(dets)
    if n_hi == n_lo == n_req:
        verdict, reason = PASS, f"{n_hi} confident {obj['name']} boxes, as requested"
    elif n_hi <= n_req <= n_lo and n_hi != n_lo:
        verdict, reason = UNC, f"{n_hi} confident + {n_lo - n_hi} borderline boxes; requested {n_req}"
    else:
        verdict = FAIL
        reason = f"counted {n_hi} (up to {n_lo}) {obj['name']}, requested {n_req}"
    flags = []
    if n_lo == 0:
        flags.append("not_detected")
    return {
        "verdict": verdict, "reason": reason, "flags": flags,
        "requested": {"count": n_req},
        "predicted": {"n_hi": n_hi, "n_lo": n_lo, "signed_error": n_hi - n_req},
        "detections": {obj["name"]: _slim(dets)},
        "all_detected": n_lo > 0,
    }


# --------------------------------------------------------------------- colour
def _colour_of(entry: dict, chosen: dict, cc: dict, reader: str) -> tuple[dict | None, int, list[str]]:
    flags: list[str] = []
    rec = next((c for c in entry.get("colour", []) if c["raw_index"] == chosen["raw_index"]), None)
    if rec is None:
        return None, 0, ["no_colour_data"]
    if reader == "clip":
        if not rec.get("clip"):
            return None, 0, ["no_clip_data"]
        return rec["clip"], 1_000_000, flags
    lo, hi = cc["mask_plausible"]
    hist = rec["hist_mask"]
    if not (lo <= rec["mask_frac"] <= hi) or not hist:
        hist = rec["hist_center"]
        flags.append("mask_fallback")
    shares, n = shares_from_histogram(hist, cc)
    return shares, n, flags


def verify_colour(det: dict, prompt: dict, cfg: dict) -> dict:
    t = cfg["detection"]["colour"]
    cc = cfg["colour"]
    reader = cc["reader"]
    pass_s = cc["clip_pass_share"] if reader == "clip" else cc["pass_share"]
    fail_s = cc["clip_fail_share"] if reader == "clip" else cc["fail_share"]
    per_obj, detections, chosen_boxes = [], {}, []
    raw = {o["name"]: _objects(det, o["name"], t["tau_low"], t["tau_high"], cfg["detection"])
           for o in prompt["objects"]}
    resolved, flags = _resolve_shared({n: d for n, (d, _) in raw.items()},
                                      cfg["detection"].get("same_object_iou"))
    for o in prompt["objects"]:
        dets, entry = resolved[o["name"]], raw[o["name"]][1]
        detections[o["name"]] = _slim(dets)
        if not dets:
            per_obj.append({"name": o["name"], "required": o["colour"], "verdict": FAIL,
                            "why": "not detected", "dominant": None, "share": None})
            chosen_boxes.append(None)
            continue
        best = dets[0]
        chosen_boxes.append(best["box"])
        shares, n, f = _colour_of(entry, best, cc, reader)
        flags += [f"{o['name']}:{x}" for x in f]
        if shares is None or n < cc["min_pixels"]:
            per_obj.append({"name": o["name"], "required": o["colour"], "verdict": UNC,
                            "why": "too few colour pixels", "dominant": None, "share": None})
            continue
        v, dom = judge_object_colour(shares, o["colour"], pass_s, fail_s)
        why = f"{o['colour']} share {shares.get(o['colour'], 0):.2f}, dominant {dom}"
        if v == PASS and not best["confident"]:
            v, why = UNC, why + " (borderline detection)"
        per_obj.append({"name": o["name"], "required": o["colour"], "verdict": v, "why": why,
                        "dominant": dom, "share": round(shares.get(o["colour"], 0.0), 3),
                        "shares": {k: round(s, 3) for k, s in shares.items()}})

    a, b = per_obj
    if chosen_boxes[0] is not None and chosen_boxes[1] is not None and \
            iou(chosen_boxes[0], chosen_boxes[1]) > cc["same_region_iou"]:
        flags.append("same_region")
        verdict = UNC if FAIL not in (a["verdict"], b["verdict"]) else FAIL
    elif a["verdict"] == PASS and b["verdict"] == PASS:
        verdict = PASS
    elif FAIL in (a["verdict"], b["verdict"]):
        verdict = FAIL
    else:
        verdict = UNC

    error_type = None
    if verdict == FAIL:
        if a["dominant"] == b["required"] and b["dominant"] == a["required"]:
            error_type = "swap"
        elif a["dominant"] is not None and a["dominant"] == b["dominant"] and \
                a["dominant"] in (a["required"], b["required"]):
            error_type = "leakage"
        elif a["dominant"] is None or b["dominant"] is None:
            error_type = "missing_object"
        else:
            error_type = "wrong_colour"
    reason = "; ".join(f"{p['name']}: {p['verdict']} ({p['why']})" for p in per_obj)
    if error_type:
        reason = f"[{error_type}] " + reason
    return {
        "verdict": verdict, "reason": reason, "flags": flags,
        "requested": {o["name"]: o["colour"] for o in prompt["objects"]},
        "predicted": {p["name"]: {"dominant": p["dominant"], "share": p["share"], "verdict": p["verdict"]}
                      for p in per_obj},
        "error_type": error_type,
        "detections": detections,
        "all_detected": all(detections[o["name"]] for o in prompt["objects"]),
    }


# --------------------------------------------------------------------- spatial
def relation_holds(rel: str, a, b, c: float) -> str:
    """a, b = (cx, cy, w, h) normalised. -> 'yes' | 'opposite' | 'margin'.
    A left of B iff xA < xB - c(wA + wB); A above B iff yA < yB - c(hA + hB) (y grows downward)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    mx, my = c * (aw + bw), c * (ah + bh)
    if rel == "left of":
        yes, opp = ax < bx - mx, ax > bx + mx
    elif rel == "right of":
        yes, opp = ax > bx + mx, ax < bx - mx
    elif rel == "above":
        yes, opp = ay < by - my, ay > by + my
    elif rel == "below":
        yes, opp = ay > by + my, ay < by - my
    else:
        raise ValueError(rel)
    return "yes" if yes else ("opposite" if opp else "margin")


def verify_spatial(det: dict, prompt: dict, cfg: dict) -> dict:
    t = cfg["detection"]["spatial"]
    sc = cfg["spatial"]
    rel = prompt["relation"]["type"]
    A = prompt["objects"][prompt["relation"]["subject"]]
    B = prompt["objects"][prompt["relation"]["object"]]
    da, _ = _objects(det, A["name"], t["tau_low"], t["tau_high"], cfg["detection"])
    db, _ = _objects(det, B["name"], t["tau_low"], t["tau_high"], cfg["detection"])
    res, shared = _resolve_shared({A["name"]: da, B["name"]: db}, cfg["detection"].get("same_object_iou"))
    da, db = res[A["name"]], res[B["name"]]
    detections = {A["name"]: _slim(da), B["name"]: _slim(db)}
    base = {"requested": {"relation": rel, "subject": A["name"], "object": B["name"]},
            "detections": detections, "all_detected": bool(da) and bool(db), "flags": shared}
    missing = [o["name"] for o, d in ((A, da), (B, db)) if not d]
    if missing:
        why = " (its box was claimed by the other object)" if shared else ""
        return {**base, "verdict": FAIL, "reason": f"not detected: {', '.join(missing)}{why}",
                "predicted": {"relation": None}}
    ba, bb = da[0], db[0]
    na = normalise(ba["box"], det["width"], det["height"])
    nb = normalise(bb["box"], det["width"], det["height"])
    o = iou(ba["box"], bb["box"])
    outcome = relation_holds(rel, na, nb, sc["margin_c"])
    pred = {"relation": outcome, "a_centre": [round(na[0], 3), round(na[1], 3)],
            "b_centre": [round(nb[0], 3), round(nb[1], 3)], "iou": round(o, 3)}
    if o > sc["overlap_iou"]:
        return {**base, "verdict": UNC, "reason": f"boxes overlap (IoU {o:.2f})", "predicted": pred,
                "flags": shared + ["overlap"]}
    if outcome == "margin":
        v, r = UNC, f"centre offset within margin c={sc['margin_c']}"
    elif outcome == "yes":
        v, r = PASS, f"{A['name']} is {rel} {B['name']}"
    else:
        v, r = FAIL, f"{A['name']} is {_opposite(rel)} {B['name']}"
    flags = list(shared)
    if v == PASS and not (ba["confident"] and bb["confident"]):
        v, r = UNC, r + " (borderline detection)"
        flags.append("borderline")
    return {**base, "verdict": v, "reason": r, "predicted": pred, "flags": flags}


def _opposite(rel: str) -> str:
    return {"left of": "right of", "right of": "left of", "above": "below", "below": "above"}[rel]


# --------------------------------------------------------------------- dispatch
SKILL_RULES = {"counting": verify_counting, "colour": verify_colour, "spatial": verify_spatial}


def verify(det: dict, prompt: dict, cfg: dict) -> dict:
    out = SKILL_RULES[prompt["skill"]](det, prompt, cfg)
    out.update({
        "image_id": det["image_id"], "prompt_id": prompt["prompt_id"], "model": det["model"],
        "seed": det["seed"], "skill": prompt["skill"], "split": det.get("split"),
        "config_hash": config_hash(cfg),
    })
    return out
