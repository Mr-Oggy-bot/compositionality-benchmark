"""Planned figures (Section 8) from the result files.

    python -m compbench.figures

  fig3_examples.png      example images with boxes + verdict reasons (swap, merge, uncertain)
  fig4_accuracy.png      strict accuracy per skill, CI bars, upper bound marked (headline)
  fig5_difficulty.png    counting vs N (H3); typical vs atypical; swap vs leakage (H4)
  fig6_validation.png    confusion matrices vs human reference; false-pass/false-fail per model
  fig7_taxonomy.png      error taxonomy: generation vs verifier failures
"""
from __future__ import annotations

import argparse

import numpy as np

from .common import FIGURES_DIR, MODELS, SKILLS, TABLES_DIR, image_path, load_json
from .score import load_verdicts

NAMES = {"sd15": "SD-1.5", "sdxl": "SDXL"}
COL = {"sd15": "#4C78A8", "sdxl": "#E45756"}
SKILL_NAMES = {"counting": "Counting", "colour": "Colour binding", "spatial": "Spatial"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight"})
    return plt


def fig4(summary: dict) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = np.arange(len(SKILLS))
    w = 0.36
    for k, m in enumerate(summary["models"]):
        sk = summary["skills"][m]
        acc = np.array([sk[s]["strict_acc"] for s in SKILLS])
        lo = np.array([sk[s]["strict_lo"] for s in SKILLS])
        hi = np.array([sk[s]["strict_hi"] for s in SKILLS])
        up = np.array([sk[s]["upper_bound"] for s in SKILLS])
        pos = x + (k - 0.5) * w
        ax.bar(pos, acc, w * 0.92, color=COL[m], label=NAMES[m])
        ax.errorbar(pos, acc, yerr=[acc - lo, hi - acc], fmt="none", ecolor="black", lw=0.8, capsize=2)
        ax.scatter(pos, up, marker="_", s=120, color="black", lw=1.2, zorder=3)
    ax.scatter([], [], marker="_", color="black", label="upper bound (pass + uncertain)")
    ax.set_xticks(x, [SKILL_NAMES[s] for s in SKILLS])
    ax.set_ylabel("Strict accuracy")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.savefig(FIGURES_DIR / "fig4_accuracy.png")
    plt.close(fig)


def fig5(summary: dict) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.3))
    D = summary["difficulty"]
    for m in summary["models"]:
        cnt = D.get(m, {}).get("counting", {}).get("N", {})
        Ns = sorted(cnt, key=int)
        if Ns:
            a = np.array([cnt[n]["acc"] for n in Ns])
            lo = np.array([cnt[n]["lo"] for n in Ns])
            hi = np.array([cnt[n]["hi"] for n in Ns])
            axes[0].errorbar([int(n) for n in Ns], a, yerr=[a - lo, hi - a], marker="o", color=COL[m],
                             label=NAMES[m], capsize=2, lw=1.2)
    axes[0].set(xlabel="Requested count N", ylabel="Strict accuracy", title="Counting vs N (H3)", ylim=(0, 1))
    axes[0].set_xticks([2, 3, 4, 5])
    axes[0].legend(frameon=False, fontsize=7)
    w = 0.36
    for k, m in enumerate(summary["models"]):
        tw = D.get(m, {}).get("colour", {}).get("twin", {})
        vals = [tw.get(t, {}).get("acc", np.nan) for t in ("typical", "atypical")]
        axes[1].bar(np.arange(2) + (k - 0.5) * w, vals, w * 0.92, color=COL[m], label=NAMES[m])
    axes[1].set_xticks([0, 1], ["typical", "atypical"])
    axes[1].set(title="Prior-conflict twins (H4)", ylim=(0, 1))
    for k, m in enumerate(summary["models"]):
        ft = summary["skills"][m].get("colour", {}).get("fail_types", {})
        types = ["swap", "leakage", "wrong_colour", "missing_object"]
        axes[2].bar(np.arange(4) + (k - 0.5) * w, [ft.get(t, 0) for t in types], w * 0.92, color=COL[m])
    axes[2].set_xticks(range(4), ["swap", "leakage", "wrong", "missing"], fontsize=7)
    axes[2].set(title="Colour failure types", ylabel="# failed images")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_difficulty.png")
    plt.close(fig)


def fig6(hv: dict) -> None:
    plt = _plt()
    from .human import HUMAN_CHOICES
    fig, axes = plt.subplots(1, 4, figsize=(8.5, 2.3), gridspec_kw={"width_ratios": [1, 1, 1, 1.3]})
    short = ["pass", "fail", "c.t."]
    for ax, s in zip(axes[:3], SKILLS):
        cm = np.array(hv["per_skill"][s]["confusion"])
        ax.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(3), short)
        ax.set_yticks(range(3), short)
        k = hv["per_skill"][s]["kappa"]
        ax.set_title(f"{SKILL_NAMES[s]}  Îº={k:.2f}", fontsize=8)
        ax.set_xlabel("verifier")
    src = hv.get("reference_source", {})
    automated = any(any(key in a.lower() for key in ("automated", "claude", "vlm", "ai")) for a in
                    src.get("annotators_A", []) + src.get("annotators_B", []))
    axes[0].set_ylabel("AI reference (Claude)" if automated else "human reference")
    ax = axes[3]
    x = np.arange(len(SKILLS))
    w = 0.2
    for k, m in enumerate(MODELS):
        pm = hv["per_model_skill"].get(m, {})
        fp = [pm.get(s, {}).get("false_pass_rate", np.nan) for s in SKILLS]
        ff = [pm.get(s, {}).get("false_fail_rate", np.nan) for s in SKILLS]
        ax.bar(x + (2 * k - 1.5) * w, fp, w * 0.9, color=COL[m], label=f"{NAMES[m]} false-pass")
        ax.bar(x + (2 * k - 0.5) * w, ff, w * 0.9, color=COL[m], alpha=0.45, hatch="//",
               label=f"{NAMES[m]} false-fail")
    ax.set_xticks(x, ["Count", "Colour", "Spatial"])
    ax.set(ylim=(0, 1), title="Differential verifier error")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_validation.png")
    plt.close(fig)


def fig7(hv: dict) -> None:
    plt = _plt()
    tax = hv.get("taxonomy", {})
    keys = [f"{m}/{s}" for m in MODELS for s in SKILLS if f"{m}/{s}" in tax]
    if not keys:
        return
    cats = ["generation failure (verifier correct)", "detector miss", "hallucination", "merge/duplicate",
            "mask error", "colour misread", "geometric ambiguity", "genuine human ambiguity", "unassigned"]
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(6, 2.6))
    left = np.zeros(len(keys))
    for i, c in enumerate(cats):
        vals = np.array([tax[k].get(c, 0) for k in keys])
        if vals.sum() == 0:
            continue
        ax.barh(range(len(keys)), vals, left=left, color="#9e9e9e" if i == 0 else cmap(i), label=c)
        left += vals
    ax.set_yticks(range(len(keys)), [f"{NAMES[k.split('/')[0]]} Â· {SKILL_NAMES[k.split('/')[1]]}" for k in keys])
    ax.set_xlabel("# validation images (reference = fail, or verifier disagrees)")
    ax.legend(frameon=False, fontsize=6, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.savefig(FIGURES_DIR / "fig7_taxonomy.png")
    plt.close(fig)


def fig3() -> None:
    """Pick one colour swap, one counting merge/over-count, one uncertain case."""
    plt = _plt()
    from PIL import Image
    V = [v for m in MODELS for v in load_verdicts("test", m)]
    picks = []
    swap = next((v for v in V if v.get("error_type") == "swap"), None)
    merge = next((v for v in V if v["skill"] == "counting" and v["verdict"] == "fail"
                  and v["predicted"]["signed_error"] < 0 and v["predicted"]["n_lo"] > 0), None)
    unc = next((v for v in V if v["verdict"] == "uncertain"), None)
    for title, v in (("colour swap", swap), ("merge / under-count", merge), ("uncertain", unc)):
        if v:
            picks.append((title, v))
    if not picks:
        return
    fig, axes = plt.subplots(1, len(picks), figsize=(2.6 * len(picks), 3.2))
    axes = np.atleast_1d(axes)
    cols = ["#ff7f0e", "#1f77b4"]
    for ax, (title, v) in zip(axes, picks):
        img = Image.open(image_path("test", v["model"], v["prompt_id"], v["seed"]))
        ax.imshow(img)
        for k, (noun, dets) in enumerate(v["detections"].items()):
            for d in dets:
                x0, y0, x1, y1 = d["box"]
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color=cols[k % 2],
                                           lw=1.5, ls="-" if d["confident"] else "--"))
        ax.set_title(f"{title} ({NAMES[v['model']]})", fontsize=8)
        ax.set_xlabel(v["reason"][:110], fontsize=6, wrap=True)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_examples.png")
    plt.close(fig)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    made = []
    summ = TABLES_DIR / "test_summary.json"
    if summ.exists():
        s = load_json(summ)
        fig4(s)
        fig5(s)
        made += ["fig4", "fig5"]
        try:
            fig3()
            made.append("fig3")
        except FileNotFoundError as e:
            print(f"fig3 skipped (image missing: {e})")
    hv = TABLES_DIR / "human_validation.json"
    if hv.exists():
        h = load_json(hv)
        fig6(h)
        fig7(h)
        made += ["fig6", "fig7"]
    print(f"Figures written to {FIGURES_DIR}: {', '.join(made) or 'none (no results yet)'}")


if __name__ == "__main__":
    main()
