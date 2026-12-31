"""T21 · Conceptual valley geometry schematic.
Two 1D cross-sections (symmetric bowl, asymmetric trench) beside an oblique curved-valley
schematic whose foreground cut uses the exact same asymmetric profile."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import io, landscape


DATA_SCHEMA = {
    "sym_half_samples": {"type": "list[float]", "required": True, "desc": "Positive symmetric step offsets mirrored around 0 in panel (a)"},
    "asym_samples": {"type": "list[float]", "required": True, "desc": "Sampled parameter coordinates along the asymmetric trench in panel (b)"},
    "curve_offsets": {"type": "list[float]", "required": True, "desc": "Cross-valley offsets of the constant-step path in panel (c)"},
    "titles": {"type": "list[str]", "required": False, "shape": (3,), "desc": "Three panel titles [(a), (b), (c)]"},
    "caption_a": {"type": "str", "required": False, "desc": "Bottom takeaway caption in panel (a)"},
    "caption_b": {"type": "str", "required": False, "desc": "Bottom takeaway caption in panel (b)"},
    "caption_c": {"type": "str", "required": False, "desc": "Bottom takeaway caption in panel (c)"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T21."""
    return {
        "sym_half_samples": [0.28, 0.54, 0.78, 1.05],
        "asym_samples": [-1.50, -1.26, -1.01, -0.73, -0.48, -0.26, 0.32, 0.54],
        "curve_offsets": [-0.69, -1.26, -0.31, -1.38, -0.54, -1.04, -0.38, -0.83],
        "titles": ["(a) Symmetric bowl", "(b) Asymmetric valley", "(c) Curved valley (schematic)"],
        "caption_a": "Mean at minimum",
        "caption_b": "Shift from minimum",
        "caption_c": "Decay follows the bend",
    }


def _normalize(d: dict) -> dict:
    for key in ("sym_half_samples", "asym_samples", "curve_offsets"):
        arr = np.asarray(d.get(key, []), dtype=float)
        if arr.ndim != 1 or arr.size < 2 or not np.isfinite(arr).all():
            raise ValueError(f"{key} must be a finite 1D list with >= 2 values")
        d[key] = arr.tolist()
    if any(v <= 0 for v in d["sym_half_samples"]):
        raise ValueError("sym_half_samples must be strictly positive")
    if d.get("titles") is not None and len(d["titles"]) != 3:
        raise ValueError("titles must contain exactly 3 strings")
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ) into validated T21 data."""
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def _bowl(u):
    return 0.62 * u**2


def _trench(u):
    outer = 0.12 * np.maximum(-u, 0.0)**1.5 + 0.83 * np.maximum(u, 0.0)**2
    return outer + 0.50 * (1.0 - np.exp(-0.5 * (u / 0.115)**2))


def _bend(s):
    return 2.15 * s**2 - 1.1 * s


def _project(s, u):
    height = _trench(u) + 0.24 * (1.0 - s)
    return _bend(s) + 0.83 * u, 1.05 - 1.3 * s + 0.47 * height, height


def draw(data=None):
    """Symmetric bowl, asymmetric valley, and oblique curved-valley schematic."""
    d = adapt_data(data)
    titles = d.get("titles") or ["(a) Symmetric bowl", "(b) Asymmetric valley", "(c) Curved valley (schematic)"]
    fill_col = style.THEME.get("valley_fill", style.THEME["region_alt"])

    fig, axes = plt.subplots(
        1, 3, figsize=style.figsize(2.52),
        gridspec_kw=dict(width_ratios=[0.86, 1.04, 1.5], wspace=0.10),
    )
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.05, top=0.86)
    a, b, c = axes
    for ax in axes:
        ax.set_axis_off()

    def _section(ax, profile, limits, samples):
        u = np.linspace(*limits, 400)
        ax.fill_between(u, -0.13, profile(u), color=fill_col, lw=0)
        ax.plot(u, profile(u), color=style.INK2, lw=1.7)
        ax.scatter(samples, profile(samples), s=18, facecolor=style.BLUES[0],
                   edgecolor=style.INK2, lw=0.6, zorder=4)
        center = float(samples.mean())
        ax.plot(0.0, 0.0, **style.dot(style.RED, ms=10 if ax is a else 6, zorder=5))
        ax.plot(center, profile(center), marker="D", color=style.BLUE, ms=5.2,
                mec="white", mew=0.85, zorder=6)
        ax.set(xlim=(limits[0] - 0.07, limits[1] + 0.07), ylim=(-0.34, 1.27))
        return center

    left = np.asarray(d["sym_half_samples"], dtype=float)
    _section(a, _bowl, (-1.33, 1.33), np.r_[-left, left])
    a.set_title(titles[0])
    s_edge = float(left.max())
    a.plot([-s_edge, s_edge], [_bowl(s_edge)] * 2, color=style.GRAY, ls=style.DASH_S, lw=0.9)
    a.text(0.0, min(0.81, float(_bowl(s_edge)) + 0.12), "Balanced steps", color=style.INK2, fontsize=7.0, ha="center")
    a.text(0.0, -0.25, d.get("caption_a", "Mean at minimum"), color=style.BLUES[2], fontsize=7.5, ha="center")

    limits = (-1.65, 0.88)
    samples = np.asarray(d["asym_samples"], dtype=float)
    m = _section(b, _trench, limits, samples)
    b.set_title(titles[1])
    b.annotate("Mean", (m, _trench(m)), xytext=(-0.62, 1.02), ha="center",
               color=style.BLUES[2], fontsize=7.5,
               arrowprops=dict(arrowstyle="->", color=style.BLUE, lw=0.8, shrinkB=5))
    b.text(-1.26, 0.26, "Gentle\nslope", ha="center", color=style.INK2, fontsize=7.0)
    b.text(0.54, 0.22, "Steep\nwall", ha="center", color=style.INK2, fontsize=7.0)
    b.plot([m, m], [-0.07, _trench(m)], color=style.BLUE, ls=style.DOT, lw=0.9)
    b.annotate("", (0.0, -0.09), xytext=(m, -0.09),
               arrowprops=dict(arrowstyle="<->", lw=0.8, color=style.INK2))
    b.text(m / 2.0, -0.25, d.get("caption_b", "Shift from minimum"), ha="center", fontsize=7.5, color=style.INK)

    c.set_title(titles[2])
    s_grid, u_grid = np.meshgrid(np.linspace(0, 1, 180), np.linspace(*limits, 240))
    gx, gy, gh = _project(s_grid, u_grid)
    scale = landscape.loss_scale(gh, bands=9)
    edges = scale.norm.boundaries
    c.contourf(gx, gy, gh, levels=edges, cmap=scale.cmap, norm=scale.norm)
    c.contour(gx, gy, gh, levels=edges[1:-1], colors=style.INK2, linewidths=0.5, alpha=0.6)
    for xx, yy in [(gx[0], gy[0]), (gx[-1], gy[-1]), (gx[:, 0], gy[:, 0])]:
        c.plot(xx, yy, color=style.GRAY, lw=0.7)
    c.fill_between(gx[:, -1], -0.39, gy[:, -1], color=fill_col, lw=0, zorder=3)
    c.plot(gx[:, -1], gy[:, -1], color=style.INK2, lw=1.6, zorder=4)

    offsets = np.asarray(d["curve_offsets"], dtype=float)
    progress = np.linspace(0.06, 0.51, offsets.size)
    px, py, _ = _project(progress, offsets)
    c.plot(px, py, color=style.INK2, lw=0.9, marker="o", ms=3.4,
           mfc=style.BLUES[0], mec=style.INK2, mew=0.55, zorder=5)
    t_line = np.linspace(progress[0], 1.0, 160)
    dx, dy, _ = _project(t_line, offsets[0] * np.exp(-10.0 * (t_line - t_line[0])) * (1.0 - t_line) / (1.0 - t_line[0]))
    c.plot(dx, dy, color=style.RED, lw=1.85, zorder=6)
    c.annotate("", (dx[116], dy[116]), (dx[106], dy[106]),
               arrowprops=dict(arrowstyle="->", color=style.RED, lw=1.5), zorder=7)
    c.plot(px[0], py[0], **style.dot(style.INK, ms=5.2, zorder=8))
    c.plot(dx[-1], dy[-1], **style.dot(style.RED, ms=6.0, zorder=8))
    c.text(px[0], py[0] + 0.20, "Start", ha="center", fontsize=7.2, color=style.INK)

    s_mean = float(progress.mean())
    u_mean = float((px.mean() - _bend(s_mean)) / 0.83)
    mx, my, _ = _project(s_mean, u_mean)
    c.plot(mx, my, marker="D", ms=5.8, color=style.BLUE, mec="white", mew=0.85, zorder=9)
    c.annotate("Wide-step mean", (mx, my), xytext=(-1.60, 0.12), color=style.BLUES[2],
               fontsize=7.4, arrowprops=dict(arrowstyle="->", color=style.BLUE, lw=0.8, shrinkB=6))
    c.text(0.1, -0.56, d.get("caption_c", "Decay follows the bend"), color=style.REDS[2], fontsize=7.5, ha="center")
    c.set(xlim=(-1.74, 1.85), ylim=(-0.66, 1.83))

    stats = {
        "mean_offset": style.r_half(m, 4),
        "row_misalignment_pt": style.r_half(style.check_row(fig, axes), 2),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
