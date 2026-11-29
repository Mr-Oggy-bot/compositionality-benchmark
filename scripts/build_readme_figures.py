"""Render README charts from committed results; no inference or score changes.

Run: python scripts/build_readme_figures.py
Requires the existing requirements-cpu.txt environment.
"""
from pathlib import Path
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables"
OUTPUT = ROOT / "docs/figures"
SKILLS = ("counting", "colour", "spatial")
LABELS = ("Counting", "Colour binding", "Spatial relations")
INK = "#17243B"
MUTED = "#536176"
BLUE = "#3765A8"
ORANGE = "#E57B37"
GREEN = "#187657"


def style(axis, grid_axis):
    axis.set_axisbelow(True)
    axis.grid(axis=grid_axis, color="#E5EAF1", linewidth=0.8)
    axis.tick_params(length=0, colors=MUTED, pad=8)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_facecolor("#F7F9FC")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": INK, "axes.labelcolor": MUTED,
        "axes.titleweight": "bold", "axes.titlesize": 13,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    summary = json.loads((TABLES / "test_summary.json").read_text(encoding="utf-8"))
    reference = json.loads((TABLES / "human_validation.json").read_text(encoding="utf-8"))
    figure, (scores, corrected) = plt.subplots(1, 2, figsize=(13.5, 4.7))
    figure.subplots_adjust(left=0.065, right=0.97, top=0.77, bottom=0.19, wspace=0.37)
    figure.suptitle("Model scores and sensitivity to grader error", x=0.065, y=0.97,
                    ha="left", fontsize=18, fontweight="bold")
    figure.text(0.065, 0.89, "1,500 test images | 300 frozen prompts | 95% bootstrap confidence intervals",
                color=MUTED, fontsize=11)
    style(scores, "y")
    x = np.arange(3)
    for offset, model, name, color in ((-0.18, "sd15", "SD-1.5", BLUE),
                                       (0.18, "sdxl", "SDXL", ORANGE)):
        rows = [summary["skills"][model][skill] for skill in SKILLS]
        means = np.array([r["strict_acc"] for r in rows])
        lower = means - np.array([r["strict_lo"] for r in rows])
        upper = np.array([r["strict_hi"] for r in rows]) - means
        positions = x + offset
        scores.bar(positions, means, width=0.32, color=color, label=name, zorder=3)
        scores.errorbar(positions, means, yerr=[lower, upper], fmt="none", capsize=4,
                        color=INK, linewidth=1.2, zorder=4)
        for position, mean, error in zip(positions, means, upper):
            scores.text(position, mean + error + 0.025, f"{mean:.1%}", ha="center",
                        va="bottom", fontsize=10, fontweight="bold")
    scores.set(title="Automatic verifier scores", ylabel="Strict accuracy (uncertain = not passed)",
               ylim=(0, 1), xticks=x, xticklabels=LABELS)
    scores.yaxis.set_major_formatter(PercentFormatter(1))
    scores.legend(frameon=False, loc="upper right")

    style(corrected, "x")
    corrected.axvline(0, color=MUTED, linewidth=1.2, linestyle="--", zorder=2)
    for position, skill in enumerate(SKILLS):
        row = reference["ranking_check"][skill]
        mean, lower, upper = row["human_delta"], row["lo"], row["hi"]
        color = GREEN if row["ranking_robust"] else MUTED
        corrected.errorbar(mean * 100, position,
                           xerr=[[100 * (mean - lower)], [100 * (upper - mean)]],
                           fmt="o", markersize=8, capsize=5, linewidth=2, color=color, zorder=3)
        corrected.annotate(f"{mean * 100:+.1f} pp", (mean * 100, position),
                           xytext=(0, 13), textcoords="offset points", ha="center",
                           color=color, fontsize=10, fontweight="bold")
    corrected.set(title="After correction using one AI reference", xlabel="SDXL minus SD-1.5 (percentage points)",
                  yticks=np.arange(3), yticklabels=LABELS, xlim=(-20, 70), ylim=(2.55, -0.6))
    figure.text(0.065, 0.045, "SD-1.5: seeds 0-3; SDXL: seed 1.", color=MUTED, fontsize=10)
    figure.text(0.565, 0.045, "100 AI-labelled images; only the colour interval excludes zero.",
                color=MUTED, fontsize=10)
    figure.savefig(OUTPUT / "benchmark_overview.png", dpi=180,
                   metadata={"Description": "Source: results/tables/test_summary.json and human_validation.json"})
    plt.close(figure)

    with (TABLES / "ablation.csv").open(encoding="utf-8", newline="") as stream:
        rows = {r["arm"]: r for r in csv.DictReader(stream)}
    values = [float(rows[arm]["kappa"]) for arm in ("start_hsv", "tuned_hsv", "tuned_clip")]
    figure, axis = plt.subplots(figsize=(9, 4.1))
    figure.subplots_adjust(left=0.10, right=0.96, top=0.72, bottom=0.20)
    figure.suptitle("Colour-reader ablation", x=0.10, y=0.97, ha="left",
                    fontsize=18, fontweight="bold")
    figure.text(0.10, 0.86, "Same 80 development images and AI reference labels; no test tuning",
                color=MUTED, fontsize=11)
    style(axis, "y")
    axis.bar(np.arange(3), values, width=0.55, color=["#A3B3C8", BLUE, ORANGE], zorder=3)
    for x, value in enumerate(values):
        axis.text(x, value + 0.035, f"{value:.3f}", ha="center", fontweight="bold", fontsize=12)
    axis.set(ylim=(0, 1), ylabel="Cohen's kappa vs AI reference", xticks=np.arange(3),
             xticklabels=["HSV / initial", "HSV / tuned", "CLIP / tuned"])
    gain = values[2] - values[1]
    figure.text(0.10, 0.055, f"Tuned CLIP adds {gain:.3f} agreement over tuned HSV. Descriptive development evidence.",
                color=MUTED, fontsize=10)
    figure.savefig(OUTPUT / "colour_reader_ablation.png", dpi=180,
                   metadata={"Description": "Source: results/tables/ablation.csv"})
    plt.close(figure)
    print("Rendered docs/figures/benchmark_overview.png and colour_reader_ablation.png")


if __name__ == "__main__":
    main()
