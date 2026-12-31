"""T14 · Opposing trends from the same synthetic sweep, with explicit denominators."""
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figkit"))
import style

style.apply(sys.argv[1] if len(sys.argv) > 1 else "warm")

# Lower loss is better. Compute both panels from the same three endpoints.
rate = np.array([0.25, 0.5, 1, 2, 4])
reference = np.array([2.16, 2.12, 2.09, 2.08, 2.11])
endpoint = reference + 0.017 * rate**0.7 + 0.003 * rate**1.6
average = reference + 0.003 * rate**1.6
gain = endpoint - average
available = endpoint - reference
if (available <= 0).any():
    raise ValueError("A recovery percentage needs a positive reference improvement")
share = gain / available * 100
fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 2.45), gridspec_kw=dict(wspace=0.30))
for ax in axes:
    ax.set_xscale("log", base=2)
    ax.set_xticks(rate, [f"{r:g}" for r in rate])
    ax.set(xlim=(0.20, 4.95), xlabel="Learning rate (multiple of baseline)")
    ax.minorticks_off()

a, b = axes
a.plot(rate, gain*1000, color=style.BLUE, marker="o", ms=5.4, mec="white", mew=0.9)
a.fill_between(rate, 0, gain*1000, color=style.BLUES[0], alpha=0.25, lw=0)
a.set(title="(a) Larger absolute gain", ylabel="Loss reduction (millinats)", ylim=(0, 55))
b.axhline(100, color=style.INK2, ls=style.DASH_S, lw=0.9)
b.plot(rate, share, color=style.RED, marker="D", ms=5, mec="white", mew=0.9)
b.fill_between(rate, share, 100, color=style.REDS[0], alpha=0.24, lw=0)
b.text(1.28, 94, "Unrecovered share", fontsize=7.4, color=style.REDS[2])
b.set(title="(b) Smaller share of the reference gain",
      ylabel="Reference gain recovered (%)", ylim=(52, 103))
for i, align in [(0, "left"), (-1, "right")]:
    a.annotate(f"{gain[i]*1000:.1f}", (rate[i], gain[i]*1000), xytext=(0, 7),
               textcoords="offset points", ha=align, color=style.BLUES[2], fontsize=7.5)
    b.annotate(f"{share[i]:.1f}%", (rate[i], share[i]), xytext=(0, -12),
               textcoords="offset points", ha=align, color=style.REDS[2], fontsize=7.5)

style.align_xlabels(fig, axes)
STATS = {"gain_millinats": (1000*gain).round(2).tolist(), "share_pct": share.round(2).tolist(),
         "row_misalignment_pt": style.check_row(fig, axes)}
style.save(fig, pathlib.Path(__file__).stem, HERE / "figs")
plt.close(fig)
print(STATS)
