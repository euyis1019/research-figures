"""Redraw IF-Merge Fig. 2 from the archived per-block summaries (arXiv:2612.32898v1)."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from figkit import style

BLOCKS = np.arange(12)
WA = "#6f6a64"
LINE = dict(ms=2.6, mec="white", mew=0.4, lw=1.2, zorder=3)
LEGEND = dict(fontsize=5.8, handlelength=1.5, handletextpad=0.4, borderpad=0.3,
              borderaxespad=0.3, labelspacing=0.22, framealpha=0.9)


def note(ax, x, y, text, color, ha="left", va="center"):
    ax.text(x, y, text, color=color, ha=ha, va=va, fontsize=6.3, bbox=style.bb(), zorder=5)


def overlap(ax, data):
    low, high = np.asarray(data["a1a_overlap_pair_range_pct"]).T
    mean = data["a1a_overlap_pct"]
    if not np.all((low <= mean) & (mean <= high)):
        raise ValueError("Task-pair mean outside its range")
    ax.fill_between(BLOCKS, low, high, color=style.BLUE, alpha=0.18, lw=0, zorder=2)
    ax.plot(BLOCKS, mean, "-o", color=style.BLUE, label="task pairs", **LINE)
    ax.plot(BLOCKS, data["a1a_random_pct"], color=WA, ls=style.DASH, lw=1.1,
            label="random subspaces", zorder=3)
    ax.set(ylabel="input-subspace overlap (%)", ylim=(0, 142), yticks=[0, 25, 50, 75, 100])
    ax.legend(loc="upper center", **LEGEND)


def residual(ax, data):
    ax.axhline(100, color=style.INK2, lw=1, ls=style.DASH, zorder=2)
    ax.plot(BLOCKS, data["a1b_fitting_residual_WA_pct"], "-D", color=WA, **LINE)
    ax.plot(BLOCKS, data["a1b_fitting_residual_XA_pct"], "-s", color=style.RED, **LINE)
    ax.set(ylabel="fitting residual (%)", ylim=(0, 122), yticks=[0, 25, 50, 75, 100])
    note(ax, 0, 110, "pretrained (no merging)", style.INK2)
    note(ax, 10.9, 86, "weight averaging", WA, "right")
    note(ax, 10.9, 39, r"$X_A$ (minimum)", style.RED, "right")
    note(ax, 10.9, 3, "0: every expert reproduced", style.INK2, "right", "bottom")


def curvature(ax, data):
    activation, = ax.plot(BLOCKS, data["a1c_activation_statistics_difference"],
                          color=style.BLUE, lw=1, label=r"same for $A_t$", zorder=2)
    output, = ax.plot(BLOCKS, data["a1c_curvature_difference"], "-o", color=style.GREEN,
                      label=r"$\|\Gamma_t{-}\bar\Gamma\|/\|\bar\Gamma\|$", **LINE)
    reference, = ax.plot(BLOCKS, data["a1c_curvature_same_task_reference"], color=WA,
                         lw=1.1, ls=style.DASH, label=r"$\Gamma_t$, same task", zorder=3)
    ax.set(ylabel="difference across tasks", ylim=(0, 2.75))
    ax.set_yticks([0, 0.5, 1, 1.5, 2], ["0", "0.5", "1", "1.5", "2"])
    ax.legend(handles=[output, activation, reference], loc="upper left", **LEGEND)


def gap(ax, data):
    for key, color, marker in [("expert_mean", WA, "D"), ("best_scalar", style.ORANGE, "s"),
                               ("input_only", style.RED, "o")]:
        ax.plot(BLOCKS, data[f"a1d_{key}_pct_by_block"], marker=marker, color=color, **LINE)
    # Keep the zero reference visible while showing the large gaps in later blocks.
    ax.axhline(0, color=style.BLUE, lw=1.6, zorder=2)
    ax.set_yscale("symlog", linthresh=10)
    ax.set(ylim=(-6, 6000), ylabel=r"gap (% of $Q(X^\star)$)")
    ax.set_yticks([0, 10, 100, 1000], ["0", "10", "100", "1000"])
    note(ax, 0, 1150, "weight averaging", WA)
    note(ax, 2.4, 68, "per-task scalars", style.ORANGE)
    note(ax, 0.2, 8.6, r"$X_A$", style.RED)
    note(ax, 0, -3.3, r"$X^\star$", style.BLUE)
    ax.annotate("", xy=(4, data["a1d_input_only_pct_by_block"][4]), xytext=(4, 0), zorder=4,
                arrowprops=dict(arrowstyle="<->", color=style.RED, lw=0.8, shrinkA=1.2,
                                shrinkB=1.2, mutation_scale=6))
    note(ax, 4.5, 3.6, r"$Q(X_A){-}Q(X^\star)$", style.RED)


PANELS = [
    ("(a) Inputs overlap", overlap),
    ("(b) Residual is left", residual),
    ("(c) Curvature differs", curvature),
    (r"(d) $X_A$ is suboptimal", gap),
]


def fig_theory(data):
    # Each panel follows the same twelve blocks. Overlapping inputs leave a residual,
    # and task-specific curvature changes which fit minimizes the objective.
    # Keep the type sizes and label positions of the single-column paper figure.
    fig, axes = plt.subplots(2, 2, figsize=(style.VENUE_W["cvpr"][0], 2.75))
    fig.subplots_adjust(left=0.13, right=0.99, top=0.94, bottom=0.11, wspace=0.42, hspace=0.66)
    for ax, (title, draw) in zip(axes.flat, PANELS):
        draw(ax, data)
        ax.set_title(title, fontsize=8, pad=4)
        ax.set(xlim=(-0.6, 11.6), xticks=[0, 3, 6, 9, 11])
        ax.set_xlabel("transformer block", fontsize=7.2, labelpad=2)
        ax.yaxis.label.set_fontsize(7.2)
        ax.yaxis.labelpad = 2
        ax.tick_params(labelsize=6.5, length=2.5)
    stats = dict(data)
    for i, row in enumerate(axes):
        style.align_xlabels(fig, row)
        stats[f"row_{i}_misalignment_pt"] = style.check_row(fig, row)
    return fig, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("theme", choices=style.THEMES, nargs="?", default="warm")
    parser.add_argument("--panels", action="store_true", help="also export each panel separately")
    args = parser.parse_args()
    style.apply(args.theme)
    data = json.loads((HERE / "stats.json").read_text(encoding="utf-8"))
    fig, stats = fig_theory(data)
    out = HERE / "figs"
    style.save(fig, "figure2", out)
    if args.panels:
        # Tight bounding boxes follow the visible axes, preserving the original scale.
        for letter, panel in zip("abcd", fig.axes):
            for ax in fig.axes:
                ax.set_visible(ax is panel)
            style.save(fig, f"figure2{letter}", out)
    plt.close(fig)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
