"""T15 · An inclusion matrix and its row means as an update-weight staircase.
Snapshot k includes updates 1 through k. The first snapshot precedes all updates.
"""
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figkit"))
import style

style.apply(sys.argv[1] if len(sys.argv) > 1 else "warm")
n = 6
snapshots = np.arange(n)
updates = np.arange(1, n)
included = snapshots[None, :] >= updates[:, None]
weights = included.mean(axis=1)
edges = snapshots / (n-1)
fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 2.5), gridspec_kw=dict(wspace=0.24))

# Avoid a second set of hand-entered labels on the right.
a, b = axes
style.no_grid(a)
for spine in a.spines.values():
    spine.set_visible(False)
a.set(xticks=[], yticks=[], xlim=(-1.60, n+0.38), ylim=(n-0.25, -0.60))
a.set_title("(a) Which updates enter each checkpoint?")
for j in snapshots:
    a.text(j, 0, rf"$\theta_{j}$", ha="center", va="center")
a.text(n, 0, "Share", ha="center", va="center", color=style.BLUES[2], fontsize=7.5)
for i, row in zip(updates, included):
    a.text(-1, i, rf"$u_{i}$", ha="center", va="center")
    a.scatter(snapshots, [i]*n, s=46, facecolor=np.where(row, style.BLUE, "white"),
              edgecolor=np.where(row, "white", style.THEME["dark"]), lw=0.85)
    a.text(n, i, f"{row.sum()}/{n}", fontsize=8, ha="center", va="center", color=style.BLUES[2])
a.set_xlabel("Filled dots mark inherited updates")

b.stairs(weights, edges, baseline=None, color=style.BLUE, lw=1.9)
b.plot([0, 1], [1, 0], color=style.RED, ls=style.DASH, lw=1.5)
b.text(0.49, 0.85, f"{n} snapshots", color=style.BLUES[2], fontsize=7.7)
b.text(0.04, 0.13, "Dense limit\n(linear decay)", color=style.REDS[2], fontsize=7.5, bbox=style.bb())
b.set(xlim=(-0.03, 1.03), ylim=(-0.04, 1.05), yticks=[0, 0.5, 1],
      xticks=[0, 0.25, 0.5, 0.75, 1], xlabel="Fraction of window elapsed",
      ylabel="Weight on update", title="(b) Row means give the effective weights")

style.align_xlabels(fig, axes)
STATS = {"weights": weights.round(4).tolist(), "row_misalignment_pt": style.check_row(fig, axes)}
style.save(fig, pathlib.Path(__file__).stem, HERE / "figs")
plt.close(fig)
print(STATS)
