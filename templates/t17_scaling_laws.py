"""T17 · Several synthetic groups on a common axis and log-log fits for group A."""
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figkit"))
import style

style.apply(sys.argv[1] if len(sys.argv) > 1 else "warm")
fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 2.55), gridspec_kw=dict(wspace=0.36))
a, b = axes
STATS = {}
groups = [
    # effective step, recovered component, residual component (both in millinats)
    (np.array([1, 2, 4, 8, 16]), np.array([14, 23, 32, 52, 75]), np.array([0.3, 1.0, 4.3, 13, 48])),
    (np.array([1.4, 3, 6, 12]), np.array([17, 30, 42, 66]), np.array([0.6, 2.1, 8.9, 32])),
    (np.array([2.5, 5, 10, 14]), np.array([28, 35, 56, 70]), np.array([1.7, 6.1, 20, 35])),
]
for (x, gain, gap), (label, color, marker, ls) in zip(groups, [
        ("Group A", style.BLUE, "o", "-"), ("Group B", style.INK2, "^", style.DASH),
        ("Group C", style.RED, "s", style.DOT)]):
    share = 100 * gap / (gap + gain)
    a.plot(x, share, color=color, marker=marker, ls=ls, mec="white", mew=0.8,
           ms=5, lw=1.35, label=label)
    STATS[label] = share.round(2).tolist()
a.set(xlim=(0, 17), ylim=(0, 45), xticks=[0, 4, 8, 12, 16], xlabel="Effective step size",
      ylabel="Unrecovered share (%)", title="(a) Groups on a common scale")
a.legend(loc="upper left", fontsize=7)

# Fit within a single group. Plot separate markers and fits over the observed range.
x, gain, gap = groups[0]
for values, name, fam, marker, pos in [
        (gain, "Gain", style.BLUES, "o", (1.05, 60)),
        (gap, "Residual", style.REDS, "s", (3.4, 0.68))]:
    if not (np.all(x > 0) and np.all(values > 0)):
        raise ValueError("Both variables must be positive for a log-log fit")
    slope, intercept = np.polyfit(np.log(x), np.log(values), 1)
    fit = np.exp(intercept) * x**slope
    b.plot(x, fit, color=fam[1], ls=style.DASH, lw=1.3)
    b.plot(x, values, ls="none", color=fam[1], marker=marker, ms=5.6, mec="white", mew=0.9)
    b.text(*pos, rf"{name} $\propto x^{{{slope:.2f}}}$", color=fam[2], fontsize=7.7, bbox=style.bb())
    STATS[name + "_exponent"] = round(float(slope), 4)
b.set_xscale("log", base=2)
b.set_yscale("log")
b.set_xticks(x, [str(v) for v in x])
b.minorticks_off()
b.set(xlim=(0.80, 20), ylim=(0.18, 135), xlabel=r"Effective step size $x$",
      ylabel="Loss component (millinats)", title="(b) Power-law fits within group A")

style.align_xlabels(fig, axes)
STATS["row_misalignment_pt"] = style.check_row(fig, axes)
style.save(fig, pathlib.Path(__file__).stem, HERE / "figs")
plt.close(fig)
print(STATS)
