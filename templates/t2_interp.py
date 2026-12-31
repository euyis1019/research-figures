"""T2 · Interpolation panels: curve vs. chord between endpoint
losses, blue fill = below (averaging gains), red fill = above (barrier), double arrow = B."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

DATA_SCHEMA = {
    "alpha": {"type": "list[float]", "required": True, "desc": "Interpolation grid in [0, 1] (>= 3 points)"},
    "loss_late": {"type": "list[float]", "required": True, "desc": "Panel (a) convex/dipped interpolation loss"},
    "loss_early": {"type": "list[float]", "required": True, "desc": "Panel (b) barrier interpolation loss"},
    "panel_titles": {"type": "list[str]", "required": False, "desc": "Two subplot titles [(a), (b)]"},
    "xlabel": {"type": "str", "required": False, "desc": "Shared x-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Left panel y-axis label"},
    "legend_labels": {"type": "list[str]", "required": False, "desc": "Three legend labels [chord, below, above]"},
}


def default_data() -> dict:
    a = np.linspace(0.0, 1.0, 81)
    return io.json_ready({
        "alpha": a,
        "loss_late": 1.30 - 0.10 * a - 0.22 * a * (1.0 - a),
        "loss_early": 1.60 - 0.25 * a + 1.10 * a * (1.0 - a),
        "panel_titles": ["(a) Same run, late", "(b) Same run, early"],
        "xlabel": r"interpolation coefficient $\alpha$",
        "ylabel": "loss (toy)",
        "legend_labels": ["endpoint chord", "below: averaging gains", "above: barrier"],
    })


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    out = {}
    for src, dst in (("alpha", "alpha"), ("loss_late", "loss_late"), ("loss_early", "loss_early")):
        if src in cols:
            out[dst] = cols[src]
    return out


def _normalize(d: dict) -> dict:
    n = len(d["alpha"])
    if n < 3:
        raise ValueError("t2_interp: 'alpha' must contain at least 3 points")
    if len(d["loss_late"]) != n or len(d["loss_early"]) != n:
        raise ValueError("t2_interp: 'alpha', 'loss_late', and 'loss_early' must have matching lengths")
    if len(d["panel_titles"]) != 2:
        raise ValueError("t2_interp: 'panel_titles' must contain 2 titles")
    if len(d["legend_labels"]) != 3:
        raise ValueError("t2_interp: 'legend_labels' must contain 3 entries")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Compare interpolation loss and the chord between endpoint losses."""
    d = adapt_data(data)
    REDS, BLUES, INK, INK2 = style.REDS, style.BLUES, style.INK, style.INK2
    stats = {}

    a = np.asarray(d["alpha"], dtype=float)
    L_late = np.asarray(d["loss_late"], dtype=float)
    L_early = np.asarray(d["loss_early"], dtype=float)
    panels = [(L_late, BLUES[1], d["panel_titles"][0]), (L_early, REDS[1], d["panel_titles"][1])]

    fig, axes = plt.subplots(1, 2, figsize=style.figsize(2.35) if style.VENUE else (4.7, 2.35), gridspec_kw=dict(wspace=0.36))
    for ax, (L, col, title) in zip(axes, panels):
        ch = (1.0 - a) * L[0] + a * L[-1]
        style.shade_interp(ax, a, L, ch)
        ax.plot(a, ch, color=INK2, lw=1.0, ls=style.DASH)
        ax.plot(a, L, color=col)
        ax.plot([a[0], a[-1]], [L[0], L[-1]], **style.dot(col, zorder=5))
        ax.set_title(title)
        ax.set_xlim(-0.03, 1.03); ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel(d["xlabel"])
        lo, hi = min(L.min(), ch.min()), max(L.max(), ch.max()); pad = 0.12 * max(hi - lo, 1e-6)
        ax.set_ylim(lo - pad, hi + pad * 1.8)
    axes[0].set_ylabel(d["ylabel"])

    mid_idx = int(np.argmin(np.abs(a - 0.5)))
    mid = float(L_late[mid_idx] - ((1.0 - a[mid_idx]) * L_late[0] + a[mid_idx] * L_late[-1]))
    stats["late_mid_excess"] = mid
    axes[0].text(0.96, 0.93, r"$\Delta_{\rm mid}=%.3f$" % style.r_half(mid, 3), transform=axes[0].transAxes,
                 ha="right", va="top", fontsize=8.5)

    ch = (1.0 - a) * L_early[0] + a * L_early[-1]
    k = int(np.argmax(L_early - ch)); B = float((L_early - ch)[k]); stats["early_barrier"] = B
    axes[1].annotate("", xy=(a[k], L_early[k]), xytext=(a[k], ch[k]),
                     arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8, shrinkA=0, shrinkB=0))
    axes[1].text(a[k] - 0.055, ch[k] + 0.45 * B, r"$\mathcal{B}=%.3f$" % style.r_half(B, 3),
                 ha="right", va="center", fontsize=7.5)

    ll = d["legend_labels"]
    handles = [Line2D([], [], color=INK2, lw=1.0, ls=style.DASH, label=ll[0]),
               Patch(color=BLUES[0], alpha=0.6, label=ll[1]),
               Patch(color=REDS[0], alpha=0.6, label=ll[2])]
    lo, hi = axes[1].get_ylim(); axes[1].set_ylim(lo, hi + 0.26 * max(hi - lo, 0.5))
    axes[1].legend(handles=handles, loc="upper right", fontsize=7, borderaxespad=0.5)

    style.align_xlabels(fig, axes)
    stats["row_misalignment_pt"] = style.check_row(fig, axes)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
