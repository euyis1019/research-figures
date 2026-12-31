"""T16 · Stacked positive components beside an independent distance bound.
The example uses synthetic loss gaps and orthogonal distance components.
"""
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figkit"))
import style

style.apply(sys.argv[1] if len(sys.argv) > 1 else "warm")
rate = np.array([0.5, 1, 2, 4])
sampling = np.array([1.8, 2.6, 3.3, 3.8])
residual = np.array([0.9, 2.4, 5.5, 11.2])
total = sampling + residual
if np.any(sampling < 0) or np.any(residual < 0) or np.any(total == 0):
    raise ValueError("For signed terms use a diverging chart")

fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 2.55), gridspec_kw=dict(wspace=0.33))
a, b = axes
pos = np.arange(len(rate))
a.bar(pos, sampling, width=0.57, color=style.ORANGE, label="Sampling error")
a.bar(pos, residual, bottom=sampling, width=0.57, color=style.RED, label="Residual error")
a.grid(visible=False, axis="x")
a.tick_params(axis="x", length=0)
a.set(title="(a) Loss gap by source", ylabel="Loss gap (millinats)", ylim=(0, 19),
      xlabel="Learning rate (multiple of baseline)")
a.set_xticks(pos, [f"{r:g}" for r in rate])
a.legend(loc="upper left", fontsize=7)
style.label_values(a, pos, total, fmt="{:.1f}", dy=0.5, color=style.INK)

# Each distance vector has a component within the span and a fixed orthogonal
# component. The best fit can remove only the former.
parallel = np.array([2.6, 4.5, 6.4, 8.6])
normal = np.array([5.5, 8.1, 12.5, 18.4])
base = np.hypot(parallel, normal)
bound = 100 * normal / base
candidate = 100 * np.hypot(0.68*parallel, normal) / base
b.axhline(100, color=style.BLUE, ls=style.DASH_S, lw=1.2, label="Baseline")
b.plot(rate, candidate, color=style.RED, marker="^", ms=5.6, mec="white", mew=0.8, label="Reweighted")
b.plot(rate, bound, color=style.INK, marker="s", ms=4.8, mec="white", mew=0.8, label="Lower bound")
b.fill_between(rate, 65, bound, color=style.REDS[0], alpha=0.2, lw=0)
b.set_xscale("log", base=2)
b.set_xticks(rate, [f"{r:g}" for r in rate])
b.set(title="(b) Distance after reweighting", xlabel="Learning rate (multiple of baseline)",
      ylabel="Distance (% of baseline)", xlim=(0.35, 5.65), ylim=(65, 103))
b.text(1.45, 81.0, "Unattainable by reweighting", ha="center", fontsize=7.5, color=style.REDS[2])
b.legend(loc="lower left", fontsize=6.7)

style.align_xlabels(fig, axes)
STATS = {"total_millinats": total.round(2).tolist(), "bound_pct": bound.round(2).tolist(),
         "candidate_pct": candidate.round(2).tolist(), "row_misalignment_pt": style.check_row(fig, axes)}
style.save(fig, pathlib.Path(__file__).stem, HERE / "figs")
plt.close(fig)
print(STATS)
