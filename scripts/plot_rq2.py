"""Draw the RQ2 paired effects and sensitivity curves from the public aggregates."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).resolve().parents[1]
PANELS = (
    ("dice", "A   Dice", 100, "Percentage points"),
    ("thin_recall", "B   Thin-structure recall", 100, "Percentage points"),
    ("assd", "C   ASSD", 1, "Normalized distance"),
)
CONTROLS = (
    ("B_RP", "Fourier coordinates", "#bf722b"),
    ("RS_center", "Center intensity", "#5575aa"),
)
STAGES = (
    ("structure_k", "k", "A   Local neighborhood", "Number of neighbors, K"),
    ("hks_dimensions", "d", "B   Diffusion scales", "Number of HKS scales, D"),
    ("spectral_init", "init", "C   Spectral projection", "Initialization SD"),
)


def load_result(filename):
    return json.loads((ROOT / "results" / filename).read_text(encoding="utf-8"))


def plot_effects(contrasts):
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.6), sharey=True, constrained_layout=True)
    for ax, (metric, title, factor, xlabel) in zip(axes, PANELS):
        for position, (control, _, color) in enumerate(CONTROLS):
            difference = contrasts[control][metric]
            low, high = (bound * factor for bound in difference["ci95"])
            ax.hlines(position, low, high, color=color, linewidth=2)
            ax.scatter(difference["diff"] * factor, position, color=color, s=30, zorder=3)
        ax.axvline(0, color="#8c969b", linestyle="--", linewidth=1)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=0.22)
    axes[0].set_yticks(range(len(CONTROLS)))
    axes[0].set_yticklabels([name for _, name, _ in CONTROLS])
    axes[0].set_ylim(len(CONTROLS) - 0.5, -0.5)
    fig.suptitle("SCaSE-Net minus control with 95% source-group bootstrap intervals")
    return fig


def plot_sensitivity(candidates):
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True, constrained_layout=True)
    for ax, (stage, key, title, xlabel) in zip(axes, STAGES):
        rows = sorted((row for row in candidates if row["stage"] == stage), key=lambda row: row[key])
        x = [row[key] for row in rows]
        scores = [row["validation"] for row in rows]
        winner = max(rows, key=lambda row: row["validation"])
        ax.plot(x, scores, color="#236572", marker="o", markersize=4)
        ax.scatter(winner[key], winner["validation"], marker="D", color="#b7521f", s=30, zorder=3)
        ax.set_xticks(x)
        if key == "init":
            ax.set_xticklabels([f"{value:.3f}" for value in x])
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Validation score")
    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "work/rq2-figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    figures = (
        ("rq2_paired_effects", plot_effects(load_result("rq2_table2.json")["dual_minus"])),
        ("rq2_sensitivity", plot_sensitivity(load_result("rq2_sensitivity.json")["candidates"])),
    )
    for basename, figure in figures:
        figure.savefig(args.output / f"{basename}.pdf")
        figure.savefig(args.output / f"{basename}.png", dpi=300)
        plt.close(figure)


if __name__ == "__main__":
    main()
