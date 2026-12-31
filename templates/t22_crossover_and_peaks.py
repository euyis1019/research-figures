"""T22 · Factorial crossover and the best sampled setting for each method.
Both panels use synthetic data. Stars mark observed maxima, including ties.
"""
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figkit"))
import style

style.apply(sys.argv[1] if len(sys.argv) > 1 else "warm")
fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 2.55), gridspec_kw=dict(wspace=0.32))
a, b = axes
STATS = {}

# Separate the effect of the current setting from the effect of the history.
for scores, label, family, marker, ls, dy in [
        ([4.2, 14.5], "Low early rate", style.BLUES, "o", "-", [-1, 0.6]),
        ([5.6, 12.8], "High early rate", style.REDS, "D", style.DASH, [0.6, -0.9])]:
    a.plot([0, 1], scores, label=label, color=family[1], marker=marker, ls=ls,
           ms=5.3, mec="white", mew=0.9)
    style.label_values(a, [0, 1], scores, fmt="{:.1f}", dy=dy, color=family[2])
    STATS[label] = scores
a.set_xticks([0, 1], ["Low", "High"])
a.set(xlim=(-0.15, 1.15), ylim=(0, 19), xlabel="Late learning rate",
      ylabel="Loss gap (millinats)", title="(a) Switch the rate halfway through")
a.legend(loc="upper left", fontsize=7)

# Keep the unsmoothed sweep visible so that a star has a precise interpretation.
rates = np.array([0.25, 0.5, 1, 2, 4, 8])
for values, name, color, marker, ls in [
        ([72, 74, 73, 70, 66, 60], "Endpoint", style.GRAY, "o", style.DOT),
        ([70, 72, 76, 75, 72, 68], "Average", style.BLUE, "D", "-"),
        ([68, 70, 74, 77, 79, 75], "Decay", style.RED, "s", style.DASH)]:
    values = np.asarray(values)
    best = values == values.max()
    b.plot(rates, values, marker=marker, ls=ls, color=color, mec="white", mew=0.8, label=name)
    b.plot(rates[best], values[best], ls="none", marker="*", ms=11, color=color,
           mec=style.INK, mew=0.65, zorder=5)
    STATS[name + "_best_rate"] = rates[best].tolist()
b.set_xscale("log", base=2)
b.set_xticks(rates, [f"{r:g}" for r in rates])
b.set(xlim=(0.2, 10), ylim=(57, 82), xlabel="Learning rate (multiple of baseline)",
      ylabel="Score (%)", title="(b) Best observed rate by method")
b.legend(loc="lower left", fontsize=6.8)

style.align_xlabels(fig, axes)
STATS["row_misalignment_pt"] = style.check_row(fig, axes)
style.save(fig, pathlib.Path(__file__).stem, HERE / "figs")
plt.close(fig)
print(STATS)
