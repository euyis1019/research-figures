"""T13 · Annotated heatmap next to a scatter with a fitted line, 1x2 row.
Heatmap: signed values use style.diverging_cmap() (REDS <- center -> BLUES, centred at 0 with
TwoSlopeNorm) drawn via vector pcolormesh (zero raster images in PDF); unsigned values use
style.tint_cmap(). no_grid(), white cell borders, true Unicode minus via style.fmt_num, numbers
in black on light cells and white on dark ones, slim inset colorbar. Scatter: BLUES[1] dots with
white edge, fit = INK2 dashed, fit statistic in an infobox() at a free corner. Both panels use
set_box_aspect(1) (alignment rule 1)."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

DATA_SCHEMA = {
    "matrix": {"type": "matrix", "required": True, "desc": "2D signed heatmap matrix (rows x cols)"},
    "row_labels": {"type": "list[str]", "required": True, "desc": "Heatmap row labels matching matrix rows"},
    "col_labels": {"type": "list[str]", "required": True, "desc": "Heatmap column labels matching matrix cols"},
    "scatter_x": {"type": "list[float]", "required": True, "desc": "Panel (b) proxy metric x values (>= 2)"},
    "scatter_y": {"type": "list[float]", "required": True, "desc": "Panel (b) target metric y values matching scatter_x"},
    "panel_titles": {"type": "list[str]", "required": False, "desc": "Two subplot titles [(a), (b)]"},
    "heatmap_xlabel": {"type": "str", "required": False, "desc": "Panel (a) x-axis label"},
    "scatter_xlabel": {"type": "str", "required": False, "desc": "Panel (b) x-axis label"},
    "scatter_ylabel": {"type": "str", "required": False, "desc": "Panel (b) y-axis label"},
    "fit_label": {"type": "str", "required": False, "desc": "Legend label for OLS fit line"},
    "runs_label": {"type": "str", "required": False, "desc": "Legend label for scatter points"},
}


def default_data() -> dict:
    rng = np.random.default_rng(3)
    M = np.round(rng.normal(0, 1.2, (5, 5)) + np.linspace(-1, 1.5, 5)[None, :], 1) + 0.0
    xv = rng.uniform(0, 1, 40)
    yv = 0.8 * xv + 0.1 + rng.normal(0, 0.08, 40)
    return io.json_ready({
        "matrix": M,
        "row_labels": [f"L{k + 1}" for k in range(5)],
        "col_labels": [f"s{k + 1}" for k in range(5)],
        "scatter_x": xv,
        "scatter_y": yv,
        "panel_titles": ["(a) Difference vs. baseline", "(b) Proxy vs. target"],
        "heatmap_xlabel": "setting",
        "scatter_xlabel": "proxy metric",
        "scatter_ylabel": "target metric",
        "fit_label": "least-squares fit",
        "runs_label": "runs",
    })


def _csv_adapter(path):
    tbl = io.load_csv_matrix(path)
    return {
        "matrix": tbl["values"],
        "row_labels": tbl["row_labels"],
        "col_labels": tbl["col_labels"],
    }


def _normalize(d: dict) -> dict:
    M = np.asarray(d["matrix"], dtype=float)
    if M.ndim != 2 or M.shape[0] < 1 or M.shape[1] < 1:
        raise ValueError("t13_heatmap_scatter: 'matrix' must be a non-empty 2D numeric array")
    if len(d["row_labels"]) != M.shape[0] or len(d["col_labels"]) != M.shape[1]:
        raise ValueError(
            f"t13_heatmap_scatter: matrix shape {M.shape} does not match row_labels ({len(d['row_labels'])}) "
            f"and col_labels ({len(d['col_labels'])})"
        )
    if len(d["scatter_x"]) != len(d["scatter_y"]) or len(d["scatter_x"]) < 2:
        raise ValueError("t13_heatmap_scatter: 'scatter_x' and 'scatter_y' must match in length (>= 2)")
    if len(d["panel_titles"]) != 2:
        raise ValueError("t13_heatmap_scatter: 'panel_titles' must contain 2 titles")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Annotated heatmap next to a scatter with a fitted line, 1x2 row."""
    d = adapt_data(data)
    BLUES, INK2 = style.BLUES, style.INK2
    stats = {}

    fig, axes = plt.subplots(1, 2, figsize=style.figsize(3.0), gridspec_kw=dict(wspace=0.55))
    fig.subplots_adjust(left=0.08, right=0.95)
    # (a) signed matrix, e.g. score difference vs. a baseline for layer x setting
    ax = axes[0]
    M = np.asarray(d["matrix"], dtype=float) + 0.0
    style.no_grid(ax)
    lim = float(np.nanmax(np.abs(M))) or 1.0
    im = ax.pcolormesh(M, cmap=style.diverging_cmap(), norm=TwoSlopeNorm(0, -lim, lim),
                       edgecolors="white", linewidth=1.2)
    ax.set_xlim(0, M.shape[1]); ax.set_ylim(M.shape[0], 0)
    ax.set_box_aspect(1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j + 0.5, i + 0.5, style.fmt_num(M[i, j], nd=1, sign=True),
                    ha="center", va="center", fontsize=7,
                    color=style.contrast_text(im.cmap(im.norm(M[i, j]))))
    ax.set_xticks(np.arange(M.shape[1]) + 0.5, d["col_labels"])
    ax.set_yticks(np.arange(M.shape[0]) + 0.5, d["row_labels"])
    ax.tick_params(length=0)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
    ax.set_xlabel(d["heatmap_xlabel"])
    ax.set_title(d["panel_titles"][0])
    cax = ax.inset_axes([1.04, 0, 0.05, 1])          # inset colorbar: does not shrink the box (rule 1)
    cb = fig.colorbar(im, cax=cax)
    cb.solids.set_rasterized(False)                 # pure vector colorbar (0 raster images in PDF)
    cb.outline.set_linewidth(0.6); cb.ax.tick_params(labelsize=7)

    # (b) scatter + least-squares fit
    ax = axes[1]
    xv = np.asarray(d["scatter_x"], dtype=float)
    yv = np.asarray(d["scatter_y"], dtype=float)
    k, b = np.polyfit(xv, yv, 1); r = float(np.corrcoef(xv, yv)[0, 1])
    x_lo, x_hi = float(xv.min()), float(xv.max())
    xx = np.linspace(min(0.0, x_lo), max(1.0, x_hi), 2)
    ax.plot(xx, k * xx + b, color=INK2, lw=1.0, ls=style.DASH, label=d["fit_label"])
    ax.plot(xv, yv, **style.dot(BLUES[1], ms=4.5, label=d["runs_label"]))
    ax.text(0.96, 0.05, "$r=%.2f$" % style.r_half(r, 2), transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.5, bbox=style.infobox())
    ax.set_box_aspect(1)
    pad = 0.03 * max(xx[1] - xx[0], 1e-6)
    ax.set_xlim(xx[0] - pad, xx[1] + pad)
    ax.set_xlabel(d["scatter_xlabel"]); ax.set_ylabel(d["scatter_ylabel"])
    ax.set_title(d["panel_titles"][1])
    ax.legend(loc="upper left", fontsize=6.8)
    stats["fit_slope"] = round(float(k), 3); stats["pearson_r"] = round(float(r), 3)

    style.align_xlabels(fig, axes)
    stats["row_misalignment_pt"] = style.check_row(fig, axes)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
