"""Build and freeze the prompt suite (O1, N1, N5).

    python -m compbench.prompts            # build test (300) + dev (30), write lock
    python -m compbench.prompts --check    # verify the frozen hashes only

Each record:
    prompt_id, split, skill, prompt, objects=[{name, count, colour}], relation,
    difficulty, pair_id, mirror_id, canonical_key
"""
from __future__ import annotations

import argparse
import random
from itertools import combinations

from . import vocab as V
from .common import PROMPTS_DIR, load_json, save_json, sha256_file, write_jsonl

TEMPLATE_VERSION = "1.0"


# ------------------------------------------------------------------ canonical keys
def canonical_key(rec: dict) -> str:
    """skill + sorted objects/attributes + normalised relation; catches semantic duplicates
    such as "A left of B" vs "B right of A"."""
    skill = rec["skill"]
    if skill == "counting":
        o = rec["objects"][0]
        return f"counting|{o['name']}|{o['count']}"
    if skill == "colour":
        parts = sorted(f"{o['colour']}:{o['name']}" for o in rec["objects"])
        return "colour|" + "|".join(parts)
    rel = rec["relation"]["type"]
    a, b = rec["objects"][0]["name"], rec["objects"][1]["name"]
    if rel == "right of":
        rel, a, b = "left of", b, a
    elif rel == "below":
        rel, a, b = "above", b, a
    return f"spatial|{a}|{rel}|{b}"


# ------------------------------------------------------------------ builders
def _counting(obj: str, n: int, pid: str, split: str) -> dict:
    return {
        "prompt_id": pid, "split": split, "skill": "counting",
        "prompt": f"a photo of {['zero','one','two','three','four','five'][n]} {V.PLURALS[obj]}",
        "objects": [{"name": obj, "count": n, "colour": None}],
        "relation": None,
        "difficulty": {"N": n, "level": "easy" if n <= 3 else "hard"},
        "pair_id": None, "mirror_id": None,
    }


def _colour(a: tuple[str, str], b: tuple[str, str], pid: str, split: str, cset: str,
            twin: str | None, pair_id: str) -> dict:
    (oa, ca), (ob, cb) = a, b
    return {
        "prompt_id": pid, "split": split, "skill": "colour",
        "prompt": f"a photo of {V.with_article(ca + ' ' + oa)} and {V.with_article(cb + ' ' + ob)}",
        "objects": [{"name": oa, "count": 1, "colour": ca}, {"name": ob, "count": 1, "colour": cb}],
        "relation": None,
        "difficulty": {"set": cset, "twin": twin},
        "pair_id": pair_id, "mirror_id": None,
    }


def _spatial(a: str, b: str, rel: str, pid: str, split: str, pair_id: str) -> dict:
    return {
        "prompt_id": pid, "split": split, "skill": "spatial",
        "prompt": f"a photo of {V.with_article(a)} {rel} {V.with_article(b)}",
        "objects": [{"name": a, "count": 1, "colour": None}, {"name": b, "count": 1, "colour": None}],
        "relation": {"type": rel, "subject": 0, "object": 1},
        "difficulty": {"axis": "horizontal" if rel in ("left of", "right of") else "vertical"},
        "pair_id": pair_id, "mirror_id": None,
    }


def _link_mirrors(records: list[dict]) -> None:
    """Colour: the swapped twin. Spatial: same pair, opposite relation."""
    by_pair: dict[str, list[dict]] = {}
    for r in records:
        if r["pair_id"]:
            by_pair.setdefault(r["pair_id"], []).append(r)
    for group in by_pair.values():
        if group[0]["skill"] == "colour":
            assert len(group) == 2
            group[0]["mirror_id"], group[1]["mirror_id"] = group[1]["prompt_id"], group[0]["prompt_id"]
        else:
            rel_to = {g["relation"]["type"]: g for g in group}
            for g in group:
                m = rel_to.get(V.MIRROR_RELATION[g["relation"]["type"]])
                g["mirror_id"] = m["prompt_id"] if m else None


def build_test(seed: int = 41) -> list[dict]:
    rng = random.Random(seed)
    out: list[dict] = []

    # Counting: 25 objects x N in {2,3,4,5} -> every object at every count.
    i = 0
    for obj in V.COUNT_OBJECTS:
        for n in V.COUNTS:
            i += 1
            out.append(_counting(obj, n, f"cnt_{i:03d}", "test"))

    # Colour binding, neutral set: 25 mirrored pairs of artefacts.
    neutral_pairs = list(combinations(V.NEUTRAL_ARTEFACTS, 2))
    rng.shuffle(neutral_pairs)
    neutral_pairs = neutral_pairs[:25]
    colour_pairs = [(c1, c2) for c1 in V.COLOURS for c2 in V.COLOURS if c1 < c2]
    rng.shuffle(colour_pairs)
    i = 0
    for k, (oa, ob) in enumerate(neutral_pairs):
        c1, c2 = colour_pairs[k % len(colour_pairs)]
        pid = f"colpair_{k + 1:02d}"
        i += 1
        out.append(_colour((oa, c1), (ob, c2), f"col_{i:03d}", "test", "neutral", None, pid))
        i += 1
        out.append(_colour((oa, c2), (ob, c1), f"col_{i:03d}", "test", "neutral", None, pid))

    # Colour binding, prior-conflict set: 5 prior objects x 5 neutral partners.
    k = 25
    for prior, (natural, atypicals) in V.PRIOR_OBJECTS.items():
        partners = [p for p in V.NEUTRAL_ARTEFACTS if p != prior]
        rng.shuffle(partners)
        for j in range(5):
            partner, atyp = partners[j], atypicals[j]
            k += 1
            pid = f"colpair_{k:02d}"
            prior_first = rng.random() < 0.5  # balance mention order, same for both twins
            typ = [(prior, natural), (partner, atyp)]
            aty = [(prior, atyp), (partner, natural)]
            if not prior_first:
                typ, aty = typ[::-1], aty[::-1]
            i += 1
            out.append(_colour(*typ, f"col_{i:03d}", "test", "prior_conflict", "typical", pid))
            i += 1
            out.append(_colour(*aty, f"col_{i:03d}", "test", "prior_conflict", "atypical", pid))

    # Spatial: 25 pairs x 4 relations.
    i = 0
    for k, (a, b) in enumerate(V.SPATIAL_PAIRS):
        for rel in V.RELATIONS:
            i += 1
            out.append(_spatial(a, b, rel, f"spa_{i:03d}", "test", f"spapair_{k + 1:02d}"))

    _link_mirrors(out)
    return out


def build_dev() -> list[dict]:
    out: list[dict] = []
    for i, (obj, n) in enumerate(V.DEV_COUNT, 1):
        out.append(_counting(obj, n, f"dev_cnt_{i:02d}", "dev"))
    i = 0
    for k, (a, b) in enumerate(V.DEV_COLOUR_NEUTRAL, 1):
        pid = f"dev_colpair_{k:02d}"
        i += 1
        out.append(_colour(a, b, f"dev_col_{i:02d}", "dev", "neutral", None, pid))
        i += 1
        out.append(_colour((a[0], b[1]), (b[0], a[1]), f"dev_col_{i:02d}", "dev", "neutral", None, pid))
    for k, (a, b) in enumerate(V.DEV_COLOUR_PRIOR, len(V.DEV_COLOUR_NEUTRAL) + 1):
        pid = f"dev_colpair_{k:02d}"
        i += 1
        out.append(_colour(a, b, f"dev_col_{i:02d}", "dev", "prior_conflict", "typical", pid))
        i += 1
        out.append(_colour((a[0], b[1]), (b[0], a[1]), f"dev_col_{i:02d}", "dev", "prior_conflict", "atypical", pid))
    i = 0
    for k, (a, b, rels) in enumerate(V.DEV_SPATIAL, 1):
        for rel in rels:
            i += 1
            out.append(_spatial(a, b, rel, f"dev_spa_{i:02d}", "dev", f"dev_spapair_{k:02d}"))
    _link_mirrors(out)
    return out


def shuffle_map(records: list[dict], seed: int = 7) -> dict[str, str]:
    """Each prompt -> a random *other* prompt of the same skill (prompt-shuffle control)."""
    rng = random.Random(seed)
    out: dict[str, str] = {}
    by_skill: dict[str, list[str]] = {}
    for r in records:
        by_skill.setdefault(r["skill"], []).append(r["prompt_id"])
    for ids in by_skill.values():
        while True:  # random derangement
            perm = ids[:]
            rng.shuffle(perm)
            if all(a != b for a, b in zip(ids, perm)):
                break
        out.update(dict(zip(ids, perm)))
    return out


# ------------------------------------------------------------------ validation
def validate(test: list[dict], dev: list[dict]) -> None:
    for recs, name in ((test, "test"), (dev, "dev")):
        keys = [canonical_key(r) for r in recs]
        dup = {k for k in keys if keys.count(k) > 1}
        assert not dup, f"duplicate prompts in {name}: {dup}"
        texts = [r["prompt"] for r in recs]
        assert len(set(texts)) == len(texts), f"duplicate prompt text in {name}"
        for r in recs:
            for o in r["objects"]:
                assert o["name"] in V.PLURALS, o["name"]
                assert o["name"] not in V.COLOURS
                if o["colour"] is not None:
                    assert o["colour"] in V.COLOURS
            if r["skill"] == "colour":
                assert r["objects"][0]["colour"] != r["objects"][1]["colour"]
                assert r["objects"][0]["name"] != r["objects"][1]["name"]
            if r["skill"] == "spatial":
                assert r["objects"][0]["name"] != r["objects"][1]["name"]
            if r["pair_id"] and r["skill"] == "colour":
                assert r["mirror_id"], r["prompt_id"]
    counts = {s: sum(r["skill"] == s for r in test) for s in ("counting", "colour", "spatial")}
    assert counts == {"counting": 100, "colour": 100, "spatial": 100}, counts
    assert len(dev) == 30, len(dev)
    overlap = V.test_vocabulary() & V.dev_vocabulary()
    assert not overlap, f"dev vocabulary overlaps test: {overlap}"
    # every count object at every N
    cnt = {(r["objects"][0]["name"], r["objects"][0]["count"]) for r in test if r["skill"] == "counting"}
    assert len(cnt) == 100
    # prior-conflict: typical twin gives the prior object its natural colour
    for r in test:
        if r["difficulty"].get("set") == "prior_conflict":
            prior = next(o for o in r["objects"] if o["name"] in V.PRIOR_OBJECTS)
            natural = V.PRIOR_OBJECTS[prior["name"]][0]
            assert (prior["colour"] == natural) == (r["difficulty"]["twin"] == "typical")


def build_and_freeze(force: bool = False) -> None:
    lock_path = PROMPTS_DIR / "prompts.lock.json"
    test, dev = build_test(), build_dev()
    for r in test + dev:
        r["canonical_key"] = canonical_key(r)
    validate(test, dev)
    if lock_path.exists() and not force:
        # Re-building must reproduce the frozen files byte for byte.
        lock = load_json(lock_path)
        tmp = PROMPTS_DIR / "_rebuild_check.jsonl"
        for name, recs in (("test.jsonl", test), ("dev.jsonl", dev)):
            write_jsonl(tmp, recs)
            if sha256_file(tmp) != lock["files"][name]:
                tmp.unlink()
                raise SystemExit(f"Rebuilt {name} differs from frozen lock. Use --force only before generation.")
        tmp.unlink()
        print("Prompt suite already frozen; rebuild reproduces it exactly.")
        return
    write_jsonl(PROMPTS_DIR / "test.jsonl", test)
    write_jsonl(PROMPTS_DIR / "dev.jsonl", dev)
    smap = {"test": shuffle_map(test), "dev": shuffle_map(dev)}
    save_json(PROMPTS_DIR / "shuffle_map.json", smap)
    lock = {
        "template_version": TEMPLATE_VERSION,
        "files": {
            "test.jsonl": sha256_file(PROMPTS_DIR / "test.jsonl"),
            "dev.jsonl": sha256_file(PROMPTS_DIR / "dev.jsonl"),
            "shuffle_map.json": sha256_file(PROMPTS_DIR / "shuffle_map.json"),
        },
        "counts": {"test": len(test), "dev": len(dev)},
    }
    save_json(lock_path, lock)
    print(f"Wrote {len(test)} test + {len(dev)} dev prompts; lock {lock['files']['test.jsonl'][:12]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite an existing lock (before generation only)")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        from .common import verify_prompt_lock
        for s in ("test", "dev"):
            print(s, verify_prompt_lock(s)[:16], "OK")
        return
    build_and_freeze(force=args.force)


if __name__ == "__main__":
    main()
