"""T3 · Loss-landscape panels next to an ordinary axis.
Shows the alignment rules: equal-aspect landscapes + set_box_aspect(1) on the plot axis;
every panel has a bottom text line (landscapes say the window, not a placeholder)."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import numpy as np
import matplotlib.pyplot as plt

DATA_SCHEMA = {
    "early_panel": {"type": "dict", "required": True, "desc": "Panel (a) dict: xs, zs, bend, title, window"},
    "late_panel": {"type": "dict", "required": True, "desc": "Panel (b) dict: xs, zs, bend, title, window"},
    "ell": {"type": "list[float]", "required": True, "desc": "Panel (c) positive path lengths"},
    "early_error": {"type": "list[float]", "required": True, "desc": "Panel (c) positive early off-path error"},
    "late_error": {"type": "list[float]", "required": True, "desc": "Panel (c) positive late off-path error"},
    "error_title": {"type": "str", "required": False, "desc": "Panel (c) title"},
    "error_xlabel": {"type": "str", "required": False, "desc": "Panel (c) x-axis label"},
    "error_ylabel": {"type": "str", "required": False, "desc": "Panel (c) y-axis label"},
    "legend_labels": {"type": "dict", "required": False, "desc": "Legend labels for valley/checkpoints/average/early/late"},
}


def river(x, bend):              # valley floor z = g(x)
    return bend * np.sin(1.4 * x)


def loss(X, Z, bend):
    return 1.5 * np.exp(-X / 2.5) + 1.0 * (Z - river(X, bend)) ** 2


def default_data() -> dict:
    rng = np.random.default_rng(1)
    xs_early = 0.0 + np.cumsum(np.full(16, 0.06)) + 0.01 * rng.standard_normal(16)
    zs_early = river(xs_early, 0.9) + 0.05 * rng.standard_normal(16)
    xs_late = 3.0 + np.cumsum(np.full(16, 0.06)) + 0.01 * rng.standard_normal(16)
    zs_late = river(xs_late, 0.05) + 0.05 * rng.standard_normal(16)
    ell = np.logspace(-1, 0.6, 10)
    return io.json_ready({
        "early_panel": {
            "xs": xs_early, "zs": zs_early, "bend": 0.9,
            "title": "(a) Early, curved path", "window": "steps 20\u2013180",
        },
        "late_panel": {
            "xs": xs_late, "zs": zs_late, "bend": 0.05,
            "title": "(b) Late, straight path", "window": "steps 2000\u20133000",
        },
        "ell": ell,
        "early_error": 0.03 * ell ** 2 + 0.004,
        "late_error": 0.004 * ell + 0.003,
        "error_title": "(c) Off-path error",
        "error_xlabel": r"path length $\ell$",
        "error_ylabel": "distance from the path",
        "legend_labels": {
            "valley": "low-loss valley",
            "checkpoints": "checkpoints",
            "average": "average",
            "early": "early window",
            "late": "late window",
        },
    })


def _normalize(d: dict) -> dict:
    for pname in ("early_panel", "late_panel"):
        p = d.get(pname)
        if not isinstance(p, dict):
            raise ValueError(f"t3_landscape_row: '{pname}' must be a dict")
        xs = p.get("xs")
        zs = p.get("zs")
        if not isinstance(xs, (list, tuple, np.ndarray)) or not isinstance(zs, (list, tuple, np.ndarray)):
            raise ValueError(f"t3_landscape_row: '{pname}' must provide numeric 'xs' and 'zs' lists")
        if len(xs) != len(zs) or len(xs) < 2:
            raise ValueError(f"t3_landscape_row: '{pname}.xs' and '{pname}.zs' must have equal length >= 2")
        if "bend" not in p:
            raise ValueError(f"t3_landscape_row: '{pname}' missing 'bend'")
    n = len(d["ell"])
    if n < 2 or len(d["early_error"]) != n or len(d["late_error"]) != n:
        raise ValueError("t3_landscape_row: 'ell', 'early_error', 'late_error' must match in length (>= 2)")
    for k in ("ell", "early_error", "late_error"):
        if np.any(np.asarray(d[k], dtype=float) <= 0):
            raise ValueError(f"t3_landscape_row: '{k}' must contain strictly positive values")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def landscape(ax, panel, fam, leg_labels):
    xs = np.asarray(panel["xs"], dtype=float)
    zs = np.asarray(panel["zs"], dtype=float)
    bend = float(panel["bend"])
    mx, mz = xs.mean(), zs.mean()
    cx, cz = 0.5 * (xs.min() + xs.max()), 0.5 * (zs.min() + zs.max())
    half = 0.5 * max(np.ptp(xs), np.ptp(zs)) + 0.15
    half *= 1.34; cz += 0.13 * half                # leave the top band free for the legend
    GX, GZ = np.meshgrid(np.linspace(cx - half, cx + half, 170), np.linspace(cz - half, cz + half, 170))
    GL = loss(GX, GZ, bend); LL = np.log(GL - GL.min() + 1e-3)
    style.no_grid(ax, facecolor=style.THEME["face"])
    ax.contourf(GX, GZ, LL, levels=14, cmap=style.tint_cmap())
    ax.contour(GX, GZ, LL, levels=14, colors=style.THEME["contour_line"], linewidths=0.5)
    rx = np.linspace(cx - half, cx + half, 200)
    ax.plot(rx, river(rx, bend), color=style.THEME["edge"], lw=0.9, ls=(0, (3, 2)), label=leg_labels["valley"])
    ax.plot(xs, zs, color=fam[1], lw=0.5, alpha=0.6)                                   # trajectory
    ax.scatter(xs, zs, s=10, color=fam[0], edgecolor=fam[2], linewidth=0.5, zorder=3, label=leg_labels["checkpoints"])
    ax.scatter([mx], [mz], s=55, marker="D", color=fam[2], edgecolor="white", linewidth=1.0, zorder=6,
               label=leg_labels["average"])
    off = abs(mz - river(mx, bend))
    ax.plot([mx, mx], [mz, river(mx, bend)], color=style.THEME["edge"], lw=1.0, zorder=5)            # off-path gap
    ax.set_xlim(cx - half, cx + half); ax.set_ylim(cz - half, cz + half)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
    ax.set_title(panel["title"])
    ax.set_xlabel(panel["window"])                                                     # informative
    ax.text(0.04, 0.05, f"gap = {style.fmt_num(off, 3)}", transform=ax.transAxes,
            fontsize=7.5, bbox=style.infobox())
    ax.legend(loc="upper left", fontsize=6.8)                                          # empty corner
    return float(off)


def draw(data=None):
    """Loss-landscape panels next to an ordinary axis."""
    d = adapt_data(data)
    REDS, BLUES = style.REDS, style.BLUES
    leg = d["legend_labels"]
    stats = {}

    fig = plt.figure(figsize=style.figsize(2.6))
    gs = fig.add_gridspec(1, 3, wspace=0.16, left=0.035, right=0.87)
    axA, axB, axC = (fig.add_subplot(gs[i]) for i in range(3))
    stats["early_offpath"] = landscape(axA, d["early_panel"], REDS, leg)
    stats["late_offpath"] = landscape(axB, d["late_panel"], BLUES, leg)

    ell = np.asarray(d["ell"], dtype=float)
    early_err = np.asarray(d["early_error"], dtype=float)
    late_err = np.asarray(d["late_error"], dtype=float)
    axC.plot(ell, early_err, "-o", color=REDS[1], ms=3.2, mec="white", mew=0.5, lw=1.5, label=leg["early"])
    axC.plot(ell, late_err, "-s", color=BLUES[1], ms=3.2, mec="white", mew=0.5, lw=1.5, label=leg["late"])
    axC.set_xscale("log"); axC.set_yscale("log")
    axC.minorticks_off()
    axC.set_xlabel(d["error_xlabel"]); axC.set_ylabel(d["error_ylabel"])
    axC.set_title(d["error_title"])
    axC.legend(loc="upper left", fontsize=6.8)
    axC.set_box_aspect(1)                       # same box shape as the equal-aspect landscapes
    axC.yaxis.set_label_position("right"); axC.yaxis.tick_right()   # landscapes have no y-axis: put it outside
    axC.spines["right"].set_visible(True); axC.spines["left"].set_visible(style.THEME["spines_top_right"])

    style.align_xlabels(fig, [axA, axB, axC])
    stats["row_misalignment_pt"] = style.check_row(fig, [axA, axB, axC])
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
