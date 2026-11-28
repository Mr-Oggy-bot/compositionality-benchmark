"""Scoring (Section 6.1-6.2): strict accuracy, upper bound, uncertain rate, pass@4, coverage,
prompt-clustered bootstrap CIs, paired SDXL - SD-1.5 comparison (Wilcoxon + Holm), difficulty
breakdowns and the automatic H1-H4 calls.

    python -m compbench.score --split test
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

from .common import MODELS, SKILLS, TABLES_DIR, VERDICTS_DIR, load_prompts, read_jsonl, save_json
from .stats import cluster_bootstrap_mean, holm, paired_bootstrap, verdict_interval, wilcoxon_p


def load_verdicts(split: str, model: str) -> list[dict]:
    path = VERDICTS_DIR / f"{split}_{model}.jsonl"
    return read_jsonl(path) if path.exists() else []


def per_prompt(verdicts: list[dict], prompts: list[dict], n_seeds_expected: int | None = None,
               field: str = "pass") -> dict[str, float]:
    """Per-prompt rate r_p. Denominator = images generated for the prompt (a prompt with no
    verdicts at all is a pipeline error, not a fail)."""
    by_p: dict[str, list[dict]] = defaultdict(list)
    for v in verdicts:
        by_p[v["prompt_id"]].append(v)
    out = {}
    for p in prompts:
        vs = by_p.get(p["prompt_id"], [])
        if not vs:
            continue
        if field == "pass":
            k = sum(v["verdict"] == "pass" for v in vs)
        elif field == "upper":
            k = sum(v["verdict"] in ("pass", "uncertain") for v in vs)
        elif field == "uncertain":
            k = sum(v["verdict"] == "uncertain" for v in vs)
        elif field == "coverage":
            k = sum(bool(v.get("all_detected")) for v in vs)
        else:
            raise ValueError(field)
        out[p["prompt_id"]] = k / len(vs)
    return out


def skill_metrics(verdicts: list[dict], prompts: list[dict], seed: int = 0) -> dict:
    r = per_prompt(verdicts, prompts)
    vals = np.array(list(r.values()))
    acc, lo, hi, _ = cluster_bootstrap_mean(vals, seed=seed)
    up = np.array(list(per_prompt(verdicts, prompts, field="upper").values()))
    unc = np.array(list(per_prompt(verdicts, prompts, field="uncertain").values()))
    cov = np.array(list(per_prompt(verdicts, prompts, field="coverage").values()))
    up_m, up_lo, up_hi, _ = cluster_bootstrap_mean(up, seed=seed)
    return {
        "n_images": len(verdicts), "n_prompts": len(r),
        "strict_acc": acc, "strict_lo": lo, "strict_hi": hi,
        "upper_bound": up_m, "upper_lo": up_lo, "upper_hi": up_hi,
        "uncertain_rate": float(unc.mean()) if unc.size else float("nan"),
        "prompt_success": float(np.mean(vals >= 0.5)) if vals.size else float("nan"),
        "pass_at_4": float(np.mean(vals > 0)) if vals.size else float("nan"),
        "coverage": float(cov.mean()) if cov.size else float("nan"),
        "blocked": sum(bool(v.get("blocked")) for v in verdicts),
    }


def difficulty_cells(prompt: dict) -> list[tuple[str, str]]:
    d = prompt["difficulty"]
    if prompt["skill"] == "counting":
        return [("N", str(d["N"])), ("level", d["level"])]
    if prompt["skill"] == "colour":
        cells = [("set", d["set"])]
        if d.get("twin"):
            cells.append(("twin", d["twin"]))
        return cells
    return [("axis", d["axis"])]


def _write_csv(path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def fmt_ci(m, lo, hi) -> str:
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def run(split: str = "test", models=MODELS) -> dict:
    prompts = load_prompts(split)
    by_skill = {s: [p for p in prompts if p["skill"] == s] for s in SKILLS}
    pmap = {p["prompt_id"]: p for p in prompts}
    V = {m: load_verdicts(split, m) for m in models}
    V = {m: v for m, v in V.items() if v}
    if not V:
        raise SystemExit(f"No verdict files for split={split}")
    summary: dict = {"split": split, "models": list(V), "skills": {}, "paired": {}, "difficulty": {}}
    headline = []

    # ------------------------------------------------ per model x skill
    for m, verdicts in V.items():
        overall = []
        for s in SKILLS:
            vs = [v for v in verdicts if v["skill"] == s]
            if not vs:
                continue
            met = skill_metrics(vs, by_skill[s])
            summary["skills"].setdefault(m, {})[s] = met
            overall.append(met["strict_acc"])
            headline.append({"model": m, "skill": s, **met})
            # per-seed spread
            seeds = sorted({v["seed"] for v in vs})
            met["per_seed"] = {str(sd): float(np.mean([v["verdict"] == "pass" for v in vs if v["seed"] == sd]))
                               for sd in seeds}
            # counting: signed error
            if s == "counting":
                errs = [v["predicted"]["signed_error"] for v in vs]
                met["mean_signed_count_error"] = float(np.mean(errs))
                met["over_count_rate"] = float(np.mean([e > 0 for e in errs]))
                met["under_count_rate"] = float(np.mean([e < 0 for e in errs]))
            if s == "colour":
                fails = [v for v in vs if v["verdict"] == "fail"]
                met["fail_types"] = {t: sum(v.get("error_type") == t for v in fails)
                                     for t in ("swap", "leakage", "wrong_colour", "missing_object")}
        summary["skills"][m]["overall"] = float(np.mean(overall)) if len(overall) == 3 else float("nan")

    # ------------------------------------------------ difficulty breakdown
    diff_rows = []
    for m, verdicts in V.items():
        cells: dict[tuple, list[dict]] = defaultdict(list)
        for v in verdicts:
            for c in difficulty_cells(pmap[v["prompt_id"]]):
                cells[(v["skill"],) + c].append(v)
        for (s, fac, lvl), vs in sorted(cells.items()):
            ps = [p for p in by_skill[s] if (fac, lvl) in difficulty_cells(p)]
            r = np.array(list(per_prompt(vs, ps).values()))
            acc, lo, hi, _ = cluster_bootstrap_mean(r)
            diff_rows.append({"model": m, "skill": s, "factor": fac, "level": lvl, "n_prompts": len(r),
                              "strict_acc": acc, "lo": lo, "hi": hi})
            summary["difficulty"].setdefault(m, {}).setdefault(s, {}).setdefault(fac, {})[lvl] = \
                {"acc": acc, "lo": lo, "hi": hi, "n_prompts": len(r)}

    # ------------------------------------------------ paired comparison
    paired_rows, pvals, deltas = [], {}, {}
    if {"sd15", "sdxl"} <= set(V):
        for s in SKILLS:
            ra = per_prompt([v for v in V["sdxl"] if v["skill"] == s], by_skill[s])
            rb = per_prompt([v for v in V["sd15"] if v["skill"] == s], by_skill[s])
            common = sorted(set(ra) & set(rb))
            if not common:
                continue
            a = np.array([ra[p] for p in common])
            b = np.array([rb[p] for p in common])
            d, lo, hi, dist = paired_bootstrap(a, b)
            deltas[s] = dist
            p = wilcoxon_p(a, b)
            pvals[s] = p
            paired_rows.append({"skill": s, "n_prompts": len(common), "delta": d, "lo": lo, "hi": hi,
                                "wilcoxon_p": p})
        adj = holm(pvals)
        for r in paired_rows:
            r["holm_p"] = adj[r["skill"]]
            r["call"] = ("inconclusive (|delta| < 0.10 region)" if r["lo"] <= 0 <= r["hi"]
                         else ("SDXL better" if r["lo"] > 0 else "SD-1.5 better"))
        summary["paired"] = {r["skill"]: r for r in paired_rows}

    # ------------------------------------------------ hypotheses H1-H4
    summary["hypotheses"] = hypotheses(summary, V, by_skill, deltas)

    # ------------------------------------------------ write
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(TABLES_DIR / f"{split}_headline.csv",
               [{k: v for k, v in r.items() if not isinstance(v, dict)} for r in headline])
    _write_csv(TABLES_DIR / f"{split}_difficulty.csv", diff_rows)
    _write_csv(TABLES_DIR / f"{split}_paired.csv", paired_rows)
    save_json(TABLES_DIR / f"{split}_summary.json", summary)
    write_markdown(summary, split)
    write_latex(summary, split)
    return summary


def hypotheses(summary: dict, V: dict, by_skill: dict, deltas: dict) -> dict:
    H: dict = {}
    P = summary.get("paired", {})
    if {"colour", "spatial"} <= set(P):
        calls = [verdict_interval(P[s]["lo"], P[s]["hi"]) for s in ("colour", "spatial")]
        H["H1"] = {"statement": "SDXL > SD-1.5 on colour binding and spatial relations",
                   "call": "supported" if all(c == "supported" for c in calls) else
                   ("not supported" if any(c == "not supported" for c in calls) else "inconclusive"),
                   "detail": {s: c for s, c in zip(("colour", "spatial"), calls)}}
    if set(deltas) == set(SKILLS):
        n = min(len(d) for d in deltas.values())
        calls = {}
        for s in ("colour", "spatial"):
            diff = deltas[s][:n] - deltas["counting"][:n]  # independent bootstrap draws
            lo, hi = np.quantile(diff, [0.025, 0.975])
            calls[s] = verdict_interval(lo, hi)
        H["H2"] = {"statement": "SDXL's counting gain is smaller than its gain on either other skill",
                   "call": "supported" if all(c == "supported" for c in calls.values()) else
                   ("not supported" if any(c == "not supported" for c in calls.values()) else "inconclusive"),
                   "detail": calls}
    # H3: counting non-increasing in N
    h3 = {}
    for m, verdicts in V.items():
        vs = [v for v in verdicts if v["skill"] == "counting"]
        if not vs:
            continue
        accs, worst = {}, "supported"
        for n in (2, 3, 4, 5):
            ps = [p for p in by_skill["counting"] if p["difficulty"]["N"] == n]
            accs[n] = per_prompt(vs, ps)
        for n in (2, 3, 4):
            a = np.array(list(accs[n + 1].values()))   # increase from n to n+1?
            b = np.array(list(accs[n].values()))
            rng = np.random.default_rng(n)
            dist = (a[rng.integers(0, a.size, (10_000, a.size))].mean(1)
                    - b[rng.integers(0, b.size, (10_000, b.size))].mean(1))
            lo, hi = np.quantile(dist, [0.025, 0.975])
            if lo > 0:
                worst = "not supported"
            elif a.mean() > b.mean() and worst == "supported":
                worst = "inconclusive"
        h3[m] = {"call": worst, "acc_by_N": {n: float(np.mean(list(accs[n].values()))) for n in accs}}
    if h3:
        calls = [d["call"] for d in h3.values()]
        H["H3"] = {"statement": "Counting accuracy is non-increasing in N for both models",
                   "call": "not supported" if "not supported" in calls else
                   ("inconclusive" if "inconclusive" in calls else "supported"), "detail": h3}
    # H4: atypical twin < typical twin, paired by pair_id
    h4 = {}
    for m, verdicts in V.items():
        vs = [v for v in verdicts if v["skill"] == "colour"]
        ps = [p for p in by_skill["colour"] if p["difficulty"].get("set") == "prior_conflict"]
        r = per_prompt(vs, ps)
        pairs: dict[str, dict] = defaultdict(dict)
        for p in ps:
            if p["prompt_id"] in r:
                pairs[p["pair_id"]][p["difficulty"]["twin"]] = r[p["prompt_id"]]
        diffs = np.array([d["typical"] - d["atypical"] for d in pairs.values() if len(d) == 2])
        if diffs.size:
            mean, lo, hi, _ = cluster_bootstrap_mean(diffs, seed=4)
            h4[m] = {"typical_minus_atypical": mean, "lo": lo, "hi": hi, "call": verdict_interval(lo, hi)}
    if h4:
        calls = [d["call"] for d in h4.values()]
        H["H4"] = {"statement": "Atypical-colour twins score below typical twins within prior-conflict pairs",
                   "call": "supported" if all(c == "supported" for c in calls) else
                   ("not supported" if "not supported" in calls else "inconclusive"), "detail": h4}
    H["H5"] = {"statement": "Verifier kappa >= 0.60 on every skill, colour binding lowest",
               "call": "pending human validation (python -m compbench.human analyse)"}
    return H


def write_markdown(summary: dict, split: str) -> None:
    L = [f"# Results â€” split `{split}`", "", "## Strict accuracy (prompt-clustered 95% CI)", "",
         "| Model | Skill | Strict acc. | Upper bound | Uncertain | pass@4 | Coverage | per-seed |",
         "|---|---|---|---|---|---|---|---|"]
    for m, sk in summary["skills"].items():
        for s in SKILLS:
            if s not in sk:
                continue
            x = sk[s]
            seeds = ", ".join(f"{v:.2f}" for v in x["per_seed"].values())
            L.append(f"| {m} | {s} | {fmt_ci(x['strict_acc'], x['strict_lo'], x['strict_hi'])} | "
                     f"{x['upper_bound']:.3f} | {x['uncertain_rate']:.3f} | {x['pass_at_4']:.3f} | "
                     f"{x['coverage']:.3f} | {seeds} |")
        L.append(f"| {m} | **overall** | {sk.get('overall', float('nan')):.3f} | | | | | |")
    if summary["paired"]:
        L += ["", "## Paired comparison  Î” = SDXL âˆ’ SD-1.5", "",
              "| Skill | Î” [95% CI] | Wilcoxon p | Holm p | Call |", "|---|---|---|---|---|"]
        for s, r in summary["paired"].items():
            L.append(f"| {s} | {fmt_ci(r['delta'], r['lo'], r['hi'])} | {r['wilcoxon_p']:.4f} | "
                     f"{r['holm_p']:.4f} | {r['call']} |")
    L += ["", "## Pre-declared hypotheses", ""]
    for h, d in summary["hypotheses"].items():
        L.append(f"- **{h}** {d['statement']}: **{d['call']}**")
    (TABLES_DIR / f"{split}_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def write_latex(summary: dict, split: str) -> None:
    names = {"sd15": "SD-1.5", "sdxl": "SDXL"}
    rows = []
    for m, sk in summary["skills"].items():
        cells = []
        for s in SKILLS:
            x = sk.get(s)
            cells.append(f"{x['strict_acc']:.3f} \\scriptsize{{[{x['strict_lo']:.3f}, {x['strict_hi']:.3f}]}}"
                         if x else "--")
        rows.append(f"{names.get(m, m)} & " + " & ".join(cells) + f" & {sk.get('overall', float('nan')):.3f} \\\\")
    if summary["paired"]:
        cells = []
        for s in SKILLS:
            r = summary["paired"].get(s)
            cells.append(f"{r['delta']:+.3f} \\scriptsize{{[{r['lo']:+.3f}, {r['hi']:+.3f}]}}" if r else "--")
        rows.append("\\midrule\n$\\Delta$ & " + " & ".join(cells) + " & \\\\")
    tex = ("\\begin{tabular}{lcccc}\n\\toprule\nModel & Counting & Colour binding & Spatial & Overall \\\\\n"
           "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    (TABLES_DIR / f"{split}_headline.tex").write_text(tex, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    args = ap.parse_args()
    s = run(args.split)
    print((TABLES_DIR / f"{args.split}_results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
