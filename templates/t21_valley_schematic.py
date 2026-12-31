"""T21 · Conceptual valley geometry. Draw the final cross-section from the
same profile as the middle panel. All points and trajectories are illustrative.
"""
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figkit"))
import style
from landscape import loss_scale

style.apply(sys.argv[1] if len(sys.argv) > 1 else "warm")
fig, axes = plt.subplots(1, 3, figsize=(style.FULL_W, 2.52),
                        gridspec_kw=dict(width_ratios=[0.86, 1.04, 1.5], wspace=0.10))
fig.subplots_adjust(left=0.01, right=0.99, bottom=0.05, top=0.86)
a, b, c = axes
for ax in axes:
    ax.set_axis_off()


def bowl(u):
    return 0.62 * u**2


def trench(u):
    outer = 0.12 * np.maximum(-u, 0)**1.5 + 0.83 * np.maximum(u, 0)**2
    return outer + 0.50 * (1 - np.exp(-0.5 * (u / 0.115)**2))


def section(ax, profile, limits, samples):
    u = np.linspace(*limits, 400)
    ax.fill_between(u, -0.13, profile(u), color=style.THEME["legend_face"], lw=0)
    ax.plot(u, profile(u), color=style.INK2, lw=1.7)
    ax.scatter(samples, profile(samples), s=18, facecolor=style.BLUES[0],
               edgecolor=style.INK2, lw=0.6, zorder=4)
    center = samples.mean()
    # A mean of parameter coordinates must be evaluated back on the profile.
    ax.plot(0, 0, **style.dot(style.RED, ms=10 if ax is a else 6, zorder=5))
    ax.plot(center, profile(center), marker="D", color=style.BLUE, ms=5.2,
            mec="white", mew=0.85, zorder=6)
    ax.set(xlim=(limits[0] - 0.07, limits[1] + 0.07), ylim=(-0.34, 1.27))
    return center


left = np.array([0.28, 0.54, 0.78, 1.05])
section(a, bowl, (-1.33, 1.33), np.r_[-left, left])
a.set_title("(a) Symmetric bowl")
a.plot([-1.05, 1.05], [bowl(1.05)]*2, color=style.GRAY, ls=style.DASH_S, lw=0.9)
a.text(0, 0.81, "Balanced steps", color=style.INK2, fontsize=7, ha="center")
a.text(0, -0.25, "Mean at minimum", color=style.BLUES[2], fontsize=7.5, ha="center")

limits = (-1.65, 0.88)
samples = np.array([-1.50, -1.26, -1.01, -0.73, -0.48, -0.26, 0.32, 0.54])
m = section(b, trench, limits, samples)
b.set_title("(b) Asymmetric valley")
b.annotate("Mean", (m, trench(m)), xytext=(-0.62, 1.02), ha="center",
           color=style.BLUES[2], fontsize=7.5, arrowprops=dict(arrowstyle="->",
           color=style.BLUE, lw=0.8, shrinkB=5))
b.text(-1.26, 0.26, "Gentle\nslope", ha="center", color=style.INK2, fontsize=7)
b.text(0.54, 0.22, "Steep\nwall", ha="center", color=style.INK2, fontsize=7)
b.plot([m, m], [-0.07, trench(m)], color=style.BLUE, ls=style.DOT, lw=0.9)
b.annotate("", (0, -0.09), xytext=(m, -0.09),
           arrowprops=dict(arrowstyle="<->", lw=0.8, color=style.INK2))
b.text(m/2, -0.25, "Shift from minimum", ha="center", fontsize=7.5)


def bend(s):
    return 2.15*s**2 - 1.1*s


def project(s, u):
    """Progress s bends the centre line. Offset u selects a point on the profile."""
    height = trench(u) + 0.24 * (1 - s)
    return bend(s) + 0.83*u, 1.05 - 1.3*s + 0.47*height, height


# Oblique drawing with a foreground cut, no quantitative axes or colour bar.
c.set_title("(c) Curved valley (schematic)")
s, u = np.meshgrid(np.linspace(0, 1, 180), np.linspace(*limits, 240))
x, y, h = project(s, u)
scale = loss_scale(h, bands=9)
edges = scale.norm.boundaries
c.contourf(x, y, h, levels=edges, cmap=scale.cmap, norm=scale.norm)
c.contour(x, y, h, levels=edges[1:-1], colors=style.INK2, linewidths=0.5, alpha=0.6)
for xx, yy in [(x[0], y[0]), (x[-1], y[-1]), (x[:, 0], y[:, 0])]:
    c.plot(xx, yy, color=style.GRAY, lw=0.7)
c.fill_between(x[:, -1], -0.39, y[:, -1], color=style.THEME["legend_face"], lw=0, zorder=3)
c.plot(x[:, -1], y[:, -1], color=style.INK2, lw=1.6, zorder=4)

# Two paths from a common start. The red path ends at the minimum in panel (b).
progress = np.linspace(0.06, 0.51, 8)
offsets = np.array([-0.69, -1.26, -0.31, -1.38, -0.54, -1.04, -0.38, -0.83])
px, py, _ = project(progress, offsets)
c.plot(px, py, color=style.INK2, lw=0.9, marker="o", ms=3.4,
       mfc=style.BLUES[0], mec=style.INK2, mew=0.55, zorder=5)
t = np.linspace(progress[0], 1, 160)
dx, dy, _ = project(t, offsets[0] * np.exp(-10*(t - t[0])) * (1 - t) / (1 - t[0]))
c.plot(dx, dy, color=style.RED, lw=1.85, zorder=6)
c.annotate("", (dx[116], dy[116]), (dx[106], dy[106]),
           arrowprops=dict(arrowstyle="->", color=style.RED, lw=1.5), zorder=7)
c.plot(px[0], py[0], **style.dot(style.INK, ms=5.2, zorder=8))
c.plot(dx[-1], dy[-1], **style.dot(style.RED, ms=6, zorder=8))
c.text(px[0], py[0]+0.20, "Start", ha="center", fontsize=7.2)
# Average in parameter coordinates, then project. The screen is nonlinear.
s_mean = progress.mean()
u_mean = (px.mean() - bend(s_mean)) / 0.83
mx, my, _ = project(s_mean, u_mean)
c.plot(mx, my, marker="D", ms=5.8, color=style.BLUE, mec="white", mew=0.85, zorder=9)
c.annotate("Wide-step mean", (mx, my), xytext=(-1.60, 0.12), color=style.BLUES[2],
           fontsize=7.4, arrowprops=dict(arrowstyle="->", color=style.BLUE, lw=0.8, shrinkB=6))
c.text(0.1, -0.56, "Decay follows the bend", color=style.REDS[2], fontsize=7.5, ha="center")
c.set(xlim=(-1.74, 1.85), ylim=(-0.66, 1.83))

STATS = {"mean_offset": round(float(m), 4), "row_misalignment_pt": style.check_row(fig, axes)}
style.save(fig, pathlib.Path(__file__).stem, HERE / "figs")
plt.close(fig)
print(STATS)
