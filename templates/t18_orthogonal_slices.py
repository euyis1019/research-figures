"""T18 · Two views of one synthetic loss field. The open circle marks the projected endpoint."""
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figkit"))
import landscape
import style
from _landscape_demo import x, y, z, xy, yz, cut, path, decay, tail, origin, end, mean, target

style.apply(sys.argv[1] if len(sys.argv) > 1 else "warm")
STATS = {"seam_max_abs": landscape.check_slices(x, y, z, xy, yz, cut, atol=1e-12)}
scale = landscape.loss_scale(xy, yz)
fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 3.1))
fig.subplots_adjust(left=0.08, right=0.86, wspace=0.31)
floor, wall = axes
landscape.contour_map(floor, x, y, xy, scale)
landscape.contour_map(wall, y, z, yz, scale)
floor.axvline(cut, ls=style.DASH_S, color=style.GRAY, lw=0.85)
wall.axhline(0, ls=style.DASH_S, color=style.GRAY, lw=0.85)


def point(ax, p, label, color, offset, marker="o", projected=False):
    ax.plot(*p, marker=marker, ls="none", ms=6, mfc="white" if projected else color,
            mec=color if projected else "white", mew=1, zorder=6)
    ax.annotate(label, p, xytext=offset, textcoords="offset points",
                ha="right" if offset[0] < 0 else "left", va="center",
                color={style.BLUE: style.BLUES[2], style.RED: style.REDS[2]}.get(color, color),
                fontsize=8, bbox=style.bb(), zorder=7)


for ax, trace, coords in [(floor, path, slice(0, 2)), (wall, tail, slice(1, 3))]:
    ax.plot(*trace[:, coords].T, color=style.INK2, lw=1.2)
    ax.scatter(*tail[:-1, coords].T, s=15, facecolor=style.BLUES[0],
               edgecolor=style.BLUES[2], lw=0.6, zorder=4)
    point(ax, mean[coords], r"$M$", style.BLUE, (-8, 3), "D")

floor.plot(*decay[:, :2].T, color=style.RED, lw=1.6)
point(floor, origin[:2], r"$O$", style.INK, (2, -11))
point(floor, target[:2], r"$D$", style.RED, (-9, -9))
point(floor, end[:2], r"$C_{\rm proj}$", style.INK2, (-9, 5), projected=True)
floor.set(title=r"(a) Floor at $z=0$", xlabel=r"Decay direction $x$", ylabel=r"Transverse direction $y$")
floor.text(0.05, 0.92, "Projected path", transform=floor.transAxes, color=style.INK, fontsize=7.2, bbox=style.bb())
wall.plot(*np.stack((end, mean))[:, 1:].T, color=style.BLUE, lw=1.6, ls=style.DASH, zorder=5)
point(wall, end[1:], r"$C$", style.INK2, (-9, 2))
wall.set(title=rf"(b) Wall at $x={cut:.1f}$", xlabel=r"Transverse direction $y$",
         ylabel=r"Out-of-plane direction $z$")
wall.text(0.05, 0.92, "Last six, projected", transform=wall.transAxes, color=style.INK, fontsize=7.2, bbox=style.bb())
bar = fig.colorbar(scale, cax=wall.inset_axes([1.055, 0, 0.055, 1]), ticks=scale.norm.boundaries[::3])
bar.set_label("Toy loss (nats)")
bar.ax.tick_params(labelsize=7)

style.align_xlabels(fig, axes)
STATS["row_misalignment_pt"] = style.check_row(fig, axes)
STATS["mean_xyz"] = (mean.round(4) + 0.).tolist()
style.save(fig, pathlib.Path(__file__).stem, HERE / "figs")
plt.close(fig)
print(STATS)
