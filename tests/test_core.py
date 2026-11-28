"""Unit tests for the CPU-side logic. Run with `python -m pytest tests` or `python tests/test_core.py`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compbench import boxes as B                       # noqa: E402
from compbench import colour as C                      # noqa: E402
from compbench import prompts as P                     # noqa: E402
from compbench import rules as R                       # noqa: E402
from compbench import stats as S                       # noqa: E402
from compbench.common import load_json, CONFIGS        # noqa: E402
from compbench.human import allocate                   # noqa: E402

CFG = load_json(CONFIGS / "verifier.start.json")   # fixed start values; the live config is frozen by calibrate


def det_record(nouns: dict, w=512, h=512) -> dict:
    return {"image_id": "x_s0", "prompt_id": "x", "model": "sd15", "seed": 0, "split": "test",
            "width": w, "height": h, "nouns": nouns}


def solid_hist(rgb, n=400):
    img = np.tile(np.array(rgb, np.uint8), (20, 20, 1))
    return C.hsv_histogram(img, np.ones((20, 20), bool))


# ------------------------------------------------------------------ prompts
def test_prompt_suite():
    test, dev = P.build_test(), P.build_dev()
    for r in test + dev:
        r["canonical_key"] = P.canonical_key(r)
    P.validate(test, dev)
    col = [r for r in test if r["skill"] == "colour"]
    assert sum(r["difficulty"]["set"] == "prior_conflict" for r in col) == 50
    by = {r["prompt_id"]: r for r in test}
    for r in test:
        if r["mirror_id"]:
            assert by[r["mirror_id"]]["mirror_id"] == r["prompt_id"]
    assert P.build_test() == P.build_test()  # deterministic


def test_canonical_key_catches_mirrored_duplicates():
    a = P._spatial("dog", "cat", "left of", "a", "test", "p")
    b = P._spatial("cat", "dog", "right of", "b", "test", "p")
    assert P.canonical_key(a) == P.canonical_key(b)


def test_shuffle_map_is_derangement_within_skill():
    test = P.build_test()
    m = P.shuffle_map(test)
    skill = {r["prompt_id"]: r["skill"] for r in test}
    assert all(k != v and skill[k] == skill[v] for k, v in m.items())


# ------------------------------------------------------------------ boxes
def test_suppression():
    dets = [
        {"box": [0, 0, 100, 100], "score": 0.5},     # instance 1
        {"box": [2, 2, 101, 99], "score": 0.45},     # duplicate of 1 -> NMS
        {"box": [200, 0, 300, 100], "score": 0.6},   # instance 2
        {"box": [0, 0, 300, 100], "score": 0.42},    # group box around 1 and 2
        {"box": [210, 10, 250, 50], "score": 0.3},   # part of 2
        {"box": [400, 400, 450, 450], "score": 0.1}, # below floor
    ]
    out = B.clean_detections(dets, 0.25, CFG["detection"])
    assert sorted(tuple(d["box"]) for d in out) == [(0, 0, 100, 100), (200, 0, 300, 100)]


# ------------------------------------------------------------------ colour
def test_hsv_labels():
    cc = CFG["colour"]
    for rgb, name in [((220, 20, 20), "red"), ((255, 140, 0), "orange"), ((240, 220, 30), "yellow"),
                      ((30, 180, 40), "green"), ((30, 60, 220), "blue"), ((140, 40, 200), "purple"),
                      ((245, 245, 245), "white"), ((60, 60, 60), "black")]:
        shares, n = C.shares_from_histogram(solid_hist(rgb), cc)
        assert max(shares, key=shares.get) == name, (rgb, shares)
        assert n == 400
    shares, n = C.shares_from_histogram(solid_hist((5, 5, 5)), cc)   # shadow: excluded
    assert n == 0


def test_rgb_to_hsv_matches_colorsys():
    import colorsys
    rng = np.random.default_rng(0)
    px = rng.integers(0, 256, (200, 3))
    ours = C.rgb_to_hsv(px.astype(np.uint8))
    for p, o in zip(px, ours):
        h, s, v = colorsys.rgb_to_hsv(*(p / 255))
        assert abs((h * 360) % 360 - o[0]) < 1e-6 or abs(abs((h * 360) - o[0]) - 360) < 1e-6
        assert abs(s - o[1]) < 1e-9 and abs(v - o[2]) < 1e-9


# ------------------------------------------------------------------ rules
def test_counting_rule():
    p = {"prompt_id": "x", "skill": "counting", "objects": [{"name": "cat", "count": 3, "colour": None}]}
    mk = lambda scores: det_record({"cat": {"dets": [{"box": [i * 100, 0, i * 100 + 80, 80], "score": s}
                                                      for i, s in enumerate(scores)], "colour": []}})
    assert R.verify(mk([0.6, 0.5, 0.45]), p, CFG)["verdict"] == "pass"
    assert R.verify(mk([0.6, 0.5, 0.3]), p, CFG)["verdict"] == "uncertain"     # 2 conf + 1 borderline
    assert R.verify(mk([0.6, 0.5]), p, CFG)["verdict"] == "fail"
    r = R.verify(mk([0.6, 0.5, 0.45, 0.42]), p, CFG)
    assert r["verdict"] == "fail" and r["predicted"]["signed_error"] == 1


def _colour_det(c_a, c_b, mask_frac=0.6):
    def entry(box, rgb):
        h = solid_hist(rgb)
        return {"dets": [{"box": box, "score": 0.6}],
                "colour": [{"raw_index": 0, "mask_frac": mask_frac, "hist_mask": h, "hist_center": h, "clip": None}]}
    return det_record({"car": entry([0, 0, 200, 200], c_a), "cup": entry([300, 300, 450, 450], c_b)})


def test_colour_rule_pass_swap_leakage():
    p = {"prompt_id": "x", "skill": "colour", "objects": [{"name": "car", "count": 1, "colour": "red"},
                                                          {"name": "cup", "count": 1, "colour": "blue"}]}
    RED, BLUE = (220, 20, 20), (30, 60, 220)
    assert R.verify(_colour_det(RED, BLUE), p, CFG)["verdict"] == "pass"
    r = R.verify(_colour_det(BLUE, RED), p, CFG)
    assert r["verdict"] == "fail" and r["error_type"] == "swap"
    r = R.verify(_colour_det(RED, RED), p, CFG)
    assert r["verdict"] == "fail" and r["error_type"] == "leakage"
    r = R.verify(_colour_det(RED, BLUE, mask_frac=0.01), p, CFG)
    assert any("mask_fallback" in f for f in r["flags"])


def test_spatial_rule():
    p = {"prompt_id": "x", "skill": "spatial", "objects": [{"name": "dog", "count": 1, "colour": None},
                                                           {"name": "cat", "count": 1, "colour": None}],
         "relation": {"type": "left of", "subject": 0, "object": 1}}
    mk = lambda a, b, sa=0.6, sb=0.6: det_record({"dog": {"dets": [{"box": a, "score": sa}], "colour": []},
                                                  "cat": {"dets": [{"box": b, "score": sb}], "colour": []}})
    assert R.verify(mk([0, 200, 100, 300], [400, 200, 500, 300]), p, CFG)["verdict"] == "pass"
    assert R.verify(mk([400, 200, 500, 300], [0, 200, 100, 300]), p, CFG)["verdict"] == "fail"
    assert R.verify(mk([200, 0, 300, 100], [210, 400, 310, 500]), p, CFG)["verdict"] == "uncertain"
    assert R.verify(mk([0, 0, 300, 300], [20, 20, 310, 310]), p, CFG)["verdict"] == "uncertain"  # overlap
    assert R.verify(mk([0, 200, 100, 300], [400, 200, 500, 300], sb=0.3), p, CFG)["verdict"] == "uncertain"
    p2 = dict(p, relation={"type": "above", "subject": 0, "object": 1})
    assert R.verify(mk([200, 0, 300, 100], [200, 400, 300, 500]), p2, CFG)["verdict"] == "pass"  # y downward
    assert R.verify(det_record({"dog": {"dets": [], "colour": []},
                                "cat": {"dets": [{"box": [0, 0, 9, 9], "score": .9}], "colour": []}}),
                    p, CFG)["verdict"] == "fail"


def test_same_region_cannot_be_two_objects():
    """Real dev failure: asked for "a bench.", GroundingDINO boxed the bicycle (IoU 0.99)."""
    p = {"prompt_id": "x", "skill": "spatial", "objects": [{"name": "bicycle", "count": 1, "colour": None},
                                                           {"name": "bench", "count": 1, "colour": None}],
         "relation": {"type": "left of", "subject": 0, "object": 1}}
    bike = [106.3, 259.3, 511.9, 486.4]
    r = R.verify(det_record({"bicycle": {"dets": [{"box": bike, "score": 0.95}], "colour": []},
                             "bench": {"dets": [{"box": [104.9, 261.2, 511.9, 485.9], "score": 0.54}],
                                       "colour": []}}), p, CFG)
    assert r["verdict"] == "fail" and "bench" in r["reason"], r
    assert "bench_box_claimed_by_bicycle" in r["flags"]
    # the losing noun falls back to its next, separate box
    r = R.verify(det_record({"bicycle": {"dets": [{"box": [0, 200, 100, 300], "score": 0.9}], "colour": []},
                             "bench": {"dets": [{"box": [1, 200, 100, 300], "score": 0.6},
                                                {"box": [400, 200, 500, 300], "score": 0.5}],
                                       "colour": []}}), p, CFG)
    assert r["verdict"] == "pass", r
    # moderate overlap (IoU ~0.82) between different objects is still "uncertain", not resolved
    r = R.verify(det_record({"bicycle": {"dets": [{"box": [0, 0, 300, 300], "score": 0.6}], "colour": []},
                             "bench": {"dets": [{"box": [20, 20, 310, 310], "score": 0.6}], "colour": []}}),
                 p, CFG)
    assert r["verdict"] == "uncertain"


def test_mirror_cannot_double_pass():
    """Same detections can never pass both a spatial prompt and its mirror."""
    rng = np.random.default_rng(1)
    for _ in range(300):
        a = sorted(rng.uniform(0, 512, 2)); b = sorted(rng.uniform(0, 512, 2))
        c = sorted(rng.uniform(0, 512, 2)); d = sorted(rng.uniform(0, 512, 2))
        det = det_record({"dog": {"dets": [{"box": [a[0], b[0], a[1], b[1]], "score": .6}], "colour": []},
                          "cat": {"dets": [{"box": [c[0], d[0], c[1], d[1]], "score": .6}], "colour": []}})
        for rel, mir in (("left of", "right of"), ("above", "below")):
            mk = lambda r: {"prompt_id": "x", "skill": "spatial", "relation": {"type": r, "subject": 0, "object": 1},
                            "objects": [{"name": "dog", "count": 1, "colour": None},
                                        {"name": "cat", "count": 1, "colour": None}]}
            v1, v2 = R.verify(det, mk(rel), CFG)["verdict"], R.verify(det, mk(mir), CFG)["verdict"]
            assert not (v1 == "pass" and v2 == "pass")


# ------------------------------------------------------------------ stats
def test_kappa():
    assert S.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    # always-"fail" verifier on 90% fail data: high agreement, kappa 0
    y = ["fail"] * 9 + ["pass"]
    assert abs(S.cohen_kappa(["fail"] * 10, y)) < 1e-12
    from sklearn.metrics import cohen_kappa_score
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 3, 80), rng.integers(0, 3, 80)
    assert abs(S.cohen_kappa(list(a), list(b)) - cohen_kappa_score(a, b)) < 1e-12


def test_holm_and_bootstrap():
    adj = S.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 and abs(adj["b"] - 0.06) < 1e-12
    m, lo, hi, _ = S.cluster_bootstrap_mean(np.r_[np.zeros(50), np.ones(50)])
    assert m == 0.5 and 0.38 < lo < 0.45 and 0.55 < hi < 0.62


def test_allocate():
    assert allocate(17, {"pass": .4, "fail": .4, "uncertain": .2}, {"pass": 99, "fail": 99, "uncertain": 99}) \
        == {"pass": 7, "fail": 7, "uncertain": 3}
    a = allocate(17, {"pass": .4, "fail": .4, "uncertain": .2}, {"pass": 2, "fail": 99, "uncertain": 99})
    assert a["pass"] == 2 and sum(a.values()) == 17


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok ", fn.__name__)
    print(f"{len(fns)} tests passed")
