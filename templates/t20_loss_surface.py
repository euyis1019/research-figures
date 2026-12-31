"""T20 · The same synthetic grid as a contour map and a loss-height surface.
For a measured grid, use evaluated heights for every point placed on the surface.
"""
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figkit"))
import landscape
import style
from _landscape_demo import x, y, xy, yz, decay, mean, loss

style.apply(sys.argv[1] if len(sys.argv) > 1 else "warm")
scale = landscape.loss_scale(xy, yz)   # keep the range of T18 and T19
fig = plt.figure(figsize=(style.FULL_W, 3.1))
grid = fig.add_gridspec(1, 2, left=0.08, right=0.94, bottom=0.19, top=0.92, wspace=0.47)
top = fig.add_subplot(grid[0])
side = fig.add_subplot(grid[1], projection="3d", computed_zorder=False)
landscape.contour_map(top, x, y, xy, scale)
top.set(xlabel=r"Direction $x$", ylabel=r"Direction $y$", xticks=[0, 0.4, 0.8, 1.2])
bar = fig.colorbar(scale, cax=top.inset_axes([1.05, 0, 0.055, 1]), ticks=scale.norm.boundaries[::3])
bar.set_label("Toy loss (nats)")
bar.ax.tick_params(labelsize=7)

# Colour cells by the mean of their four vertices. Disable lighting so the
# colour scale has exactly the same meaning in both views.
landscape.camera(side, elev=31, azim=-54)
side.set_box_aspect((1, 1, 0.62), zoom=1.06)
xx, yy = np.meshgrid(x, y)
cells = (xy[:-1, :-1] + xy[:-1, 1:] + xy[1:, :-1] + xy[1:, 1:]) / 4
side.plot_surface(xx, yy, xy, facecolors=scale.to_rgba(cells), rstride=1, cstride=1,
                  shade=False, linewidth=0, antialiased=False, zorder=1)
side.plot_wireframe(xx, yy, xy, rstride=8, cstride=8, color=style.INK2,
                    alpha=0.45, lw=0.4, zorder=2)
side.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), zlim=scale.get_clim(),
         xticks=[0, 0.6, 1.2], yticks=[0, 0.6, 1.2], zticks=scale.norm.boundaries[::4])
side.set_xlabel(r"$x$", labelpad=-1)
side.set_ylabel(r"$y$", labelpad=-1)
side.set_zlabel("Toy loss (nats)", labelpad=2)

# The decay path is in the plane. Evaluate L at the mean coordinates.
top.plot(*decay[:, :2].T, color=style.RED, lw=1.6)
side.plot(*decay[:, :2].T, loss(*decay.T), color=style.RED, lw=1.6, zorder=4)
for p, marker, color, label in [(mean, "D", style.BLUE, "Mean"), (decay[-1], "o", style.RED, "Decay")]:
    top.plot(*p[:2], marker=marker, color=color, mec="white", mew=0.9, ms=6, ls="none", label=label)
    side.scatter(*p[:2], loss(*p), marker=marker, color=color, edgecolor="white",
                 linewidth=0.9, s=34, depthshade=False, zorder=5)
top.legend(loc="upper left", fontsize=7)
top.set_title("(a) Contours on the floor")
side.set_title("(b) Loss as height", pad=5)
fig.canvas.draw()
offset = max(abs(top.bbox.y0 - side.bbox.y0), abs(top.bbox.y1 - side.bbox.y1),
             abs(top.title.get_window_extent().y0 - side.title.get_window_extent().y0))
STATS = {"box_and_title_misalignment_pt": round(float(offset * 72 / fig.dpi), 2),
         "grid_range": [float(xy.min()), float(xy.max())]}
style.save(fig, pathlib.Path(__file__).stem, HERE / "figs")
plt.close(fig)
print(STATS)
