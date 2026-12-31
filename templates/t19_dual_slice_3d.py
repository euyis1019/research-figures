"""T19 · A synthetic parameter subspace. The third coordinate is a direction.
Read loss from the same colour bar on both slices. Paths are foreground overlays.
"""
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
scale = landscape.loss_scale(xy, yz)
fig = plt.figure(figsize=(6.5, 4.8))
ax = fig.add_axes([0.04, 0.05, 0.79, 0.92], projection="3d", computed_zorder=False)
STATS = {"seam_max_abs": landscape.dual_slices(ax, x, y, z, xy, yz, cut, scale, atol=1e-12)}

# Projection guides explain which checkpoints lie off the floor.
ax.plot(path[:, 0], path[:, 1], 0, ls=style.DOT, color=style.GRAY, lw=0.85, zorder=11)
for a, b, c in tail:
    ax.plot([a, a], [b, b], [0, c], color=style.GRAY, ls=style.DOT, lw=0.65, zorder=11)
ax.plot(*path.T, color=style.INK2, lw=1.35, zorder=12, label="Constant step")
ax.plot(*decay.T, color=style.RED, lw=1.8, zorder=13, label="Decay")
ax.scatter(*tail[:-1].T, s=18, c=style.BLUES[0], edgecolors=style.BLUES[2],
           lw=0.6, depthshade=False, zorder=14)
ax.plot(*np.stack((end, mean)).T, color=style.BLUE, ls=style.DASH, lw=1.6,
        zorder=15, label=r"Endpoint to mean $C \to M$")


def anchor(p, label, color, shift, marker="o"):
    ax.scatter(*p, marker=marker, s=43, c=color, edgecolors="white", lw=1,
               depthshade=False, zorder=16)
    ax.text(*(p + shift), label, color={style.BLUE: style.BLUES[2], style.RED: style.REDS[2]}.get(color, color),
            ha="center", va="center",
            fontsize=8, bbox=style.bb(), zorder=17)


anchor(origin, r"$O$", style.INK, [-0.14, 0, -0.02])
anchor(end, r"$C$", style.INK2, [-0.10, 0.02, 0.13])
anchor(mean, r"$M$", style.BLUE, [-0.17, 0.10, -0.04], "D")
anchor(target, r"$D$", style.RED, [-0.04, -0.13, -0.10])
ax.set_xticks([0, 0.4, 0.8, 1.2])
ax.set_yticks([-0.4, 0, 0.4, 0.8, 1.2])
ax.set_zticks([-0.4, 0, 0.4, 0.8])
ax.set_xlabel(r"Decay direction $x$", labelpad=1)
ax.set_ylabel(r"Transverse direction $y$", labelpad=1)
ax.set_zlabel(r"Out-of-plane direction $z$", labelpad=1)
ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.02), fontsize=7)
bar = fig.colorbar(scale, cax=fig.add_axes([0.825, 0.27, 0.022, 0.50]),
                   ticks=scale.norm.boundaries[::2])
bar.set_label("Toy loss (nats)")
bar.ax.tick_params(labelsize=7)
STATS["loss_limits"] = list(map(float, scale.get_clim()))
STATS["mean_xyz"] = (mean.round(4) + 0.).tolist()
style.save(fig, pathlib.Path(__file__).stem, HERE / "figs")
plt.close(fig)
print(STATS)
