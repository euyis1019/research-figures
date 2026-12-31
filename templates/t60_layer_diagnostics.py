"""T60 · 2x2 shared-depth diagnostic grid & symlog suboptimality gap.
Multi-panel model-merging / representation-depth diagnostic template combining:
(a) subspace overlap with min-max pair range & random baseline, (b) fitting residuals with
100% ceiling & direct callouts, (c) cross-task curvature vs. activation statistics, and
(d) multi-order-of-magnitude symlog suboptimality gap via figkit.charts.symlog_gap_panel()."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "blocks": {"type": "list[float]", "required": False, "desc": "Block/layer depth indices (defaults to 0..N-1)"},
    "overlap_mean": {"type": "list[float]", "required": True, "desc": "Panel (a): mean input-subspace overlap (%) per block"},
    "overlap_low": {"type": "list[float]", "required": True, "desc": "Panel (a): minimum task-pair overlap (%) per block"},
    "overlap_high": {"type": "list[float]", "required": True, "desc": "Panel (a): maximum task-pair overlap (%) per block"},
    "overlap_random": {"type": "list[float]", "required": True, "desc": "Panel (a): random-subspace overlap reference (%) per block"},
    "residual_wa": {"type": "list[float]", "required": True, "desc": "Panel (b): weight-averaging fitting residual (%) per block"},
    "residual_xa": {"type": "list[float]", "required": True, "desc": "Panel (b): activation-fit X_A fitting residual (%) per block"},
    "curvature_diff": {"type": "list[float]", "required": True, "desc": "Panel (c): cross-task output curvature difference per block"},
    "curvature_ref": {"type": "list[float]", "required": True, "desc": "Panel (c): same-task disjoint-split curvature reference per block"},
    "activation_diff": {"type": "list[float]", "required": True, "desc": "Panel (c): cross-task input-statistics difference A_t per block"},
    "gap_wa": {"type": "list[float]", "required": True, "desc": "Panel (d): weight-averaging suboptimality gap (% of Q(X*))"},
    "gap_scalar": {"type": "list[float]", "required": True, "desc": "Panel (d): per-task scalar-merging suboptimality gap (% of Q(X*))"},
    "gap_xa": {"type": "list[float]", "required": True, "desc": "Panel (d): activation-fit X_A suboptimality gap (% of Q(X*))"},
    "xlabel": {"type": "str", "required": False, "desc": "Shared x-axis label across all 4 panels"},
    "titles": {"type": "list[str]", "required": False, "shape": (4,), "desc": "Four panel titles [(a), (b), (c), (d)]"},
}

_REQUIRED_SERIES = (
    "overlap_mean",
    "overlap_low",
    "overlap_high",
    "overlap_random",
    "residual_wa",
    "residual_xa",
    "curvature_diff",
    "curvature_ref",
    "activation_diff",
    "gap_wa",
    "gap_scalar",
    "gap_xa",
)


def default_data() -> dict:
    """Return canonical JSON-ready 12-block per-layer diagnostic summaries for T60."""
    return {
        "blocks": [float(i) for i in range(12)],
        "overlap_mean": [89.5, 85.4, 86.5, 84.8, 83.6, 76.5, 69.0, 61.4, 54.1, 51.4, 52.0, 54.0],
        "overlap_low": [58.6, 65.6, 72.7, 71.6, 73.9, 65.7, 59.0, 49.6, 40.4, 37.1, 38.9, 41.6],
        "overlap_high": [97.4, 95.6, 94.6, 93.2, 91.8, 87.1, 81.0, 75.0, 69.0, 66.3, 65.9, 72.1],
        "overlap_random": [19.2, 30.7, 25.9, 26.2, 28.5, 29.6, 29.9, 30.2, 31.4, 32.8, 36.0, 31.1],
        "residual_wa": [59.5, 67.0, 66.4, 73.3, 76.5, 76.1, 77.8, 77.4, 76.8, 77.3, 74.7, 71.9],
        "residual_xa": [34.9, 25.9, 24.9, 26.4, 32.8, 26.5, 24.2, 20.9, 20.3, 21.8, 22.2, 24.8],
        "curvature_diff": [0.68, 0.79, 0.82, 0.87, 0.97, 1.12, 1.22, 1.31, 1.40, 1.43, 1.50, 1.64],
        "curvature_ref": [0.31, 0.34, 0.36, 0.37, 0.38, 0.38, 0.37, 0.38, 0.37, 0.36, 0.34, 0.26],
        "activation_diff": [0.67, 0.86, 0.93, 0.96, 0.90, 1.01, 1.04, 1.06, 1.22, 1.15, 0.97, 0.56],
        "gap_wa": [58.6, 197.5, 193.0, 280.1, 169.1, 245.7, 331.4, 452.9, 399.2, 341.4, 432.8, 761.0],
        "gap_scalar": [44.2, 149.7, 137.1, 204.9, 133.6, 190.4, 244.0, 278.6, 256.4, 211.3, 209.2, 381.7],
        "gap_xa": [3.9, 2.7, 5.4, 4.8, 11.3, 21.6, 29.4, 31.3, 24.8, 39.2, 58.1, 197.6],
        "xlabel": "transformer block",
        "titles": [
            "(a) Inputs overlap",
            "(b) Residual is left",
            "(c) Curvature differs",
            r"(d) $X_A$ is suboptimal",
        ],
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    out = {}
    if "block" in cols:
        out["blocks"] = [float(v) for v in cols["block"]]
    elif "blocks" in cols:
        out["blocks"] = [float(v) for v in cols["blocks"]]
    else:
        out["blocks"] = None
    missing = [k for k in _REQUIRED_SERIES if k not in cols]
    if missing:
        raise ValueError(f"T60 CSV missing required column(s): {', '.join(missing)}")
    for k in _REQUIRED_SERIES:
        out[k] = [float(v) for v in cols[k]]
    return out


def _normalize(d: dict) -> dict:
    ref_len = None
    for key in _REQUIRED_SERIES:
        arr = np.asarray(d.get(key, []), dtype=float)
        if arr.ndim != 1 or arr.size < 2 or not np.isfinite(arr).all():
            raise ValueError(f"{key} must be a finite 1D list with >= 2 blocks")
        if ref_len is None:
            ref_len = int(arr.size)
        elif int(arr.size) != ref_len:
            raise ValueError(f"{key} length ({arr.size}) does not match block count ({ref_len})")
        d[key] = arr.tolist()

    if d.get("blocks") is None:
        d["blocks"] = [float(i) for i in range(ref_len)]
    else:
        blk = np.asarray(d["blocks"], dtype=float)
        if blk.shape != (ref_len,) or not np.isfinite(blk).all():
            raise ValueError(f"blocks must be a finite 1D list matching length {ref_len}")
        d["blocks"] = blk.tolist()

    low = np.asarray(d["overlap_low"], dtype=float)
    mean = np.asarray(d["overlap_mean"], dtype=float)
    high = np.asarray(d["overlap_high"], dtype=float)
    if not np.all((low <= mean) & (mean <= high)):
        raise ValueError("overlap_mean must lie within [overlap_low, overlap_high] for every block")

    if d.get("titles") is not None and len(d["titles"]) != 4:
        raise ValueError("titles must contain exactly 4 panel titles")
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T60 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "overlap_mean" in raw and len(raw["overlap_mean"]) != len(default_data()["overlap_mean"]):
            raw.setdefault("blocks", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def _palette() -> dict[str, str]:
    st = style.THEME.get("style", style.STYLE)
    th = style.THEME.get("name", "warm")
    if st == "modern":
        return dict(
            wa_line=style.SLATE,
            wa_text=style.SLATE_DARK,
            xa_line=style.RED,
            xa_text=style.ORANGE_DEEP,
            curv_line=style.GREEN,
            ink_note=style.INK2,
        )
    if th == "warm":
        wa_line, wa_text = "#6f6a64", "#57524c"
    else:
        wa_line, wa_text = "#646778", "#4b4e5e"
    return dict(
        wa_line=wa_line,
        wa_text=wa_text,
        xa_line=style.RED,
        xa_text="#b3290b",
        curv_line=style.GREEN,
        ink_note=style.INK2,
    )


def draw(data=None):
    """2x2 shared-depth diagnostic grid with symlog suboptimality gap panel."""
    d = adapt_data(data)
    blocks = np.asarray(d["blocks"], dtype=float)
    n = blocks.size
    pal = _palette()
    titles = d.get("titles") or [
        "(a) Inputs overlap",
        "(b) Residual is left",
        "(c) Curvature differs",
        r"(d) $X_A$ is suboptimal",
    ]
    xlabel = d.get("xlabel", "transformer block")

    line_kw = dict(ms=4.0, mec="white", mew=0.65, lw=1.45, zorder=3)
    leg_kw = dict(fontsize=7.0, handlelength=1.55, handletextpad=0.45, borderpad=0.35, labelspacing=0.25)

    fig, axes = plt.subplots(2, 2, figsize=style.figsize(4.45))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.93, bottom=0.11, wspace=0.34, hspace=0.52)
    a, b, c, g = axes.flat

    # (a) Inputs overlap
    low = np.asarray(d["overlap_low"], dtype=float)
    high = np.asarray(d["overlap_high"], dtype=float)
    mean = np.asarray(d["overlap_mean"], dtype=float)
    a.fill_between(blocks, low, high, color=style.BLUE, alpha=0.18, lw=0, zorder=2)
    a.plot(blocks, mean, "-o", color=style.BLUE, label="task pairs", **line_kw)
    a.plot(blocks, d["overlap_random"], color=pal["wa_line"], ls=style.DASH, lw=1.25,
           label="random subspaces", zorder=3)
    a.set(ylabel="input-subspace overlap (%)", ylim=(0, 146), yticks=[0, 25, 50, 75, 100])
    a.legend(loc="upper center", ncol=2, columnspacing=0.9, **leg_kw)

    # (b) Fitting residual
    x_left = float(blocks[0])
    x_right = float(blocks[-1]) - 0.1
    b.axhline(100.0, color=pal["ink_note"], lw=1.05, ls=style.DASH, zorder=2)
    b.plot(blocks, d["residual_wa"], "-D", color=pal["wa_line"], **line_kw)
    b.plot(blocks, d["residual_xa"], "-s", color=pal["xa_line"], **line_kw)
    b.set(ylabel="fitting residual (%)", ylim=(0, 126), yticks=[0, 25, 50, 75, 100])
    b.text(x_left, 112.0, "pretrained (no merging)", color=pal["ink_note"],
           ha="left", va="center", fontsize=7.0, bbox=style.bb(), zorder=5)
    b.text(x_right, 88.0, "weight averaging", color=pal["wa_text"],
           ha="right", va="center", fontsize=7.0, bbox=style.bb(), zorder=5)
    b.text(x_right, 41.0, r"$X_A$ (minimum)", color=pal["xa_text"],
           ha="right", va="center", fontsize=7.0, bbox=style.bb(), zorder=5)
    b.text(x_right, 3.5, "0: every expert reproduced", color=pal["ink_note"],
           ha="right", va="bottom", fontsize=7.0, bbox=style.bb(), zorder=5)

    # (c) Curvature differs
    act_line, = c.plot(blocks, d["activation_diff"], color=style.BLUE, lw=1.25,
                       label=r"same for $A_t$", zorder=2)
    curv_line, = c.plot(blocks, d["curvature_diff"], "-o", color=pal["curv_line"],
                        label=r"$\|\Gamma_t{-}\bar\Gamma\|/\|\bar\Gamma\|$", **line_kw)
    ref_line, = c.plot(blocks, d["curvature_ref"], color=pal["wa_line"], lw=1.25,
                       ls=style.DASH, label=r"$\Gamma_t$, same task", zorder=3)
    c_max = max(float(max(d["curvature_diff"])), float(max(d["activation_diff"])), 1.65)
    c_ylim = 2.85 if c_max <= 1.75 else c_max * 1.65
    c.set(ylabel="difference across tasks", ylim=(0.0, c_ylim))
    if c_ylim == 2.85:
        c.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        c.set_yticklabels(["0", "0.5", "1", "1.5", "2"])
    c.legend(handles=[curv_line, act_line, ref_line], loc="upper left", **leg_kw)

    # (d) Symlog suboptimality gap via reusable charts.symlog_gap_panel()
    arrow_idx = 4 if n >= 6 else max(1, n // 3)
    arrow_x = float(blocks[arrow_idx])
    span_x = float(blocks[-1] - blocks[0]) or 1.0
    scalar_x = float(blocks[0]) + (2.4 if n == 12 else 0.22 * span_x)
    gap_summary = charts.symlog_gap_panel(
        g,
        blocks,
        [
            {
                "y": d["gap_wa"],
                "label": "weight averaging",
                "marker": "D",
                "label_xy": (x_left, 1300.0),
                "ha": "left",
                "fontsize": 7.0,
            },
            {
                "y": d["gap_scalar"],
                "label": "per-task scalars",
                "marker": "s",
                "label_xy": (scalar_x, 62.0),
                "ha": "left",
                "fontsize": 7.0,
            },
            {
                "y": d["gap_xa"],
                "label": r"$X_A$",
                "marker": "o",
                "label_xy": (x_left + 0.02 * span_x, 9.2),
                "ha": "left",
                "fontsize": 7.0,
            },
        ],
        ref_y=0.0,
        ref_label={"text": r"$X^\star$", "xy": (x_left, -3.5), "ha": "left", "va": "center", "fontsize": 7.0},
        linthresh=10.0,
        ylim=(-6.5, 6500.0),
        yticks=[0, 10, 100, 1000],
        ylabel=r"gap (% of $Q(X^\star)$)",
        gap_callout={
            "x": arrow_x,
            "y0": 0.0,
            "y1": float(d["gap_xa"][arrow_idx]),
            "label": r"$Q(X_A){-}Q(X^\star)$",
            "label_xy": (arrow_x + 0.045 * span_x, 3.6),
            "ha": "left",
            "va": "center",
            "fontsize": 7.0,
        },
        legend=False,
    )

    if n == 12 and np.allclose(blocks, np.arange(12)):
        xticks = [0, 3, 6, 9, 11]
    else:
        idxs = sorted({0, n // 3, (2 * n) // 3, n - 1})
        xticks = [float(blocks[i]) for i in idxs]

    pad_x = 0.055 * span_x
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, pad=5)
        ax.set(xlim=(float(blocks[0]) - pad_x, float(blocks[-1]) + pad_x), xticks=xticks)
        ax.set_xlabel(xlabel)

    stats = {
        "n_blocks": int(n),
        "overlap_mean_avg": style.r_half(float(mean.mean()), 2),
        "residual_xa_min": style.r_half(float(min(d["residual_xa"])), 2),
        "curvature_diff_max": style.r_half(float(max(d["curvature_diff"])), 3),
        "symlog_max_gap": style.r_half(float(gap_summary["max_gap"]), 2),
    }
    for i, row in enumerate(axes):
        style.align_xlabels(fig, row)
        stats[f"row_{i}_misalignment_pt"] = style.r_half(style.check_row(fig, row), 2)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
