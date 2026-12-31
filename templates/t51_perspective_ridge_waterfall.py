"""T51 · Perspective 3D-projected dual-series ridge waterfall gallery (exact Image 1 grammar).
Uses figkit.charts.ridge_waterfall_3d(): left code-task card + 4-row semantic legend, two large
upper oblique layered probability waterfalls (with FPCL/FJC milestones, deeper arrow, and
Pre-Brewing/Brewing gradient stage rails), four downward flow arrows, and four bottom outcome
waterfalls ((a) Resolved, (b) Overprocessed, (c) Misresolved, (d) Unresolved) with pure-vector
checkmark/cross callout bubbles. 0 rasters, 0 Type 3 fonts, WCAG AA across all themes."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from figkit import charts, io


DATA_SCHEMA = {
    "x_dense": {"type": "list[float]", "required": True, "desc": "Dense class-axis evaluation grid (len M)"},
    "x_labels_full": {"type": "list[str]", "required": True, "desc": "Full x-tick labels for upper waterfalls"},
    "x_labels_compact": {"type": "list[str]", "required": True, "desc": "Compact x-tick labels for bottom outcome waterfalls"},
    "true_idx": {"type": "int", "required": True, "desc": "Index of ground-truth class on x_labels"},
    "task_title": {"type": "str", "required": False, "desc": "Heading inside top-left dashed task card"},
    "task_code": {"type": "str", "required": False, "desc": "Monospace snippet inside top-left task card"},
    "legend_labels": {"type": "list[str]", "required": False, "desc": "4 semantic legend strings [seriesA, seriesB, FPCL, FJC]"},
    "top_panels": {"type": "list[dict]", "required": True, "desc": "2 upper waterfall dicts {series_a, series_b, fpcl_idx, fjc_idx, fjc_label, stage_labels}"},
    "outcome_panels": {"type": "list[dict]", "required": True, "desc": "4 bottom outcome dicts {title, series_a, series_b, fpcl_idx, fjc_idx, callout}"},
}


def _gauss_ridge(x, mu, sig, amp):
    return amp * np.exp(-0.5 * ((x - mu) / sig) ** 2)


def _make_layers(x, n_layers, spec_fn):
    """Build smooth (L, M) probability distributions over dense class grid x."""
    out = np.zeros((n_layers, len(x)), dtype=float)
    for l_idx in range(n_layers):
        t = l_idx / max(n_layers - 1, 1)
        y = spec_fn(x, t)
        out[l_idx] = np.clip(y, 0.0, 1.0)
    return out


def default_data() -> dict:
    x_dense = np.linspace(0.0, 10.0, 140)
    n_top = 11
    n_bot = 9

    top_l_a = _make_layers(
        x_dense, n_top,
        lambda x, t: (
            _gauss_ridge(x, 5.0, 0.62 - 0.14 * t, 0.10 + 0.84 * (t ** 0.9))
            + _gauss_ridge(x, 10.0, 0.55, 0.30 * (1.0 - t) ** 1.4)
            + _gauss_ridge(x, 2.2, 0.8, 0.12 * (1.0 - t))
        ),
    )
    top_l_b = _make_layers(
        x_dense, n_top,
        lambda x, t: (
            _gauss_ridge(x, 5.0, 0.56 - 0.10 * t, 0.04 + 0.78 * (t ** 1.9))
            + _gauss_ridge(x, 3.0, 0.70, 0.24 * np.sin(np.pi * t) ** 1.3 * (1.0 - 0.65 * t))
            + _gauss_ridge(x, 10.0, 0.60, 0.36 * (1.0 - t) ** 1.2)
        ),
    )
    top_r_a = _make_layers(
        x_dense, n_top,
        lambda x, t: (
            _gauss_ridge(x, 5.0, 0.60 - 0.12 * t, 0.08 + 0.78 * (t ** 1.0))
            + _gauss_ridge(x, 10.0, 0.55, 0.28 * (1.0 - t) ** 1.3)
        ),
    )
    top_r_b = _make_layers(
        x_dense, n_top,
        lambda x, t: (
            _gauss_ridge(x, 3.0, 0.62 - 0.10 * t, 0.10 + 0.66 * (t ** 1.2))
            + _gauss_ridge(x, 7.2, 0.65, 0.18 * (1.0 - t) ** 0.7)
            + _gauss_ridge(x, 10.0, 0.60, 0.26 * (1.0 - t) ** 1.3)
        ),
    )
    bot_a_a = _make_layers(
        x_dense, n_bot,
        lambda x, t: _gauss_ridge(x, 5.0, 0.55, 0.12 + 0.80 * t) + _gauss_ridge(x, 10.0, 0.6, 0.22 * (1 - t)),
    )
    bot_a_b = _make_layers(
        x_dense, n_bot,
        lambda x, t: _gauss_ridge(x, 5.0, 0.52, 0.06 + 0.76 * (t ** 1.5)) + _gauss_ridge(x, 10.0, 0.6, 0.28 * (1 - t)),
    )
    bot_b_a = _make_layers(
        x_dense, n_bot,
        lambda x, t: _gauss_ridge(x, 5.0, 0.55, 0.14 + 0.74 * t) + _gauss_ridge(x, 7.0, 0.60, 0.16 * (t ** 2)),
    )
    bot_b_b = _make_layers(
        x_dense, n_bot,
        lambda x, t: (
            _gauss_ridge(x, 5.0, 0.58, 0.62 * np.exp(-((t - 0.55) / 0.24) ** 2))
            + _gauss_ridge(x, 7.0, 0.52, 0.05 + 0.76 * (t ** 2.4))
            + _gauss_ridge(x, 10.0, 0.60, 0.24 * (1 - t))
        ),
    )
    bot_c_a = _make_layers(
        x_dense, n_bot,
        lambda x, t: _gauss_ridge(x, 5.0, 0.56, 0.10 + 0.76 * t) + _gauss_ridge(x, 2.0, 0.65, 0.14 * (1 - t)),
    )
    bot_c_b = _make_layers(
        x_dense, n_bot,
        lambda x, t: _gauss_ridge(x, 2.0, 0.54, 0.08 + 0.74 * (t ** 1.3)) + _gauss_ridge(x, 10.0, 0.6, 0.26 * (1 - t)),
    )
    bot_d_a = _make_layers(
        x_dense, n_bot,
        lambda x, t: _gauss_ridge(x, 0.2, 0.62, 0.12 + 0.56 * t) + _gauss_ridge(x, 10.0, 0.65, 0.34 * (1 - 0.5 * t)),
    )
    bot_d_b = _make_layers(
        x_dense, n_bot,
        lambda x, t: _gauss_ridge(x, 0.2, 0.54, 0.10 + 0.68 * (t ** 1.3)) + _gauss_ridge(x, 8.0, 0.70, 0.20 * (1 - t)),
    )

    r5 = lambda a: io.json_ready(np.round(a, 5))
    return {
        "x_dense": r5(x_dense),
        "x_labels_full": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "oth"],
        "x_labels_compact": ["0", "", "2", "", "4", "5", "", "7", "", "9", "oth"],
        "true_idx": 5,
        "task_title": "Task:",
        "task_code": "a = 2\nb = a + 3\nprint(b)\nAnswer: 5",
        "legend_labels": [
            "Probing",
            "CSD",
            "FPCL: First Probing\nCorrect Layer",
            "FJC: First Joint\nCorrect Layer",
        ],
        "top_panels": [
            {
                "series_a": r5(top_l_a), "series_b": r5(top_l_b),
                "fpcl_idx": 4, "fjc_idx": 9, "fjc_label": "FJC",
                "stage_labels": ["Pre-Brewing", "Brewing"], "deeper_arrow": True,
                "right_ylabel": False,
            },
            {
                "series_a": r5(top_r_a), "series_b": r5(top_r_b),
                "fpcl_idx": 5, "fjc_idx": None, "fjc_label": "No FJC",
                "stage_labels": ["Pre-Brewing", "Brewing"], "deeper_arrow": False,
                "right_ylabel": True,
            },
        ],
        "outcome_panels": [
            {
                "title": "(a) Resolved", "series_a": r5(bot_a_a), "series_b": r5(bot_a_b),
                "fpcl_idx": 3, "fjc_idx": 5,
                "callout": {"text": "output: '5'", "ok": True, "xy": [5.0, 0.82], "xybox": [7.1, 1.30]},
            },
            {
                "title": "(b) Overprocessed", "series_a": r5(bot_b_a), "series_b": r5(bot_b_b),
                "fpcl_idx": 3, "fjc_idx": 5,
                "callout": {"text": "output: '7'", "ok": False, "xy": [7.0, 0.81], "xybox": [3.2, 1.30]},
            },
            {
                "title": "(c) Misresolved", "series_a": r5(bot_c_a), "series_b": r5(bot_c_b),
                "fpcl_idx": 3, "fjc_idx": None,
                "callout": {"text": "output: '2'", "ok": False, "xy": [2.0, 0.82], "xybox": [6.7, 1.30]},
            },
            {
                "title": "(d) Unresolved", "series_a": r5(bot_d_a), "series_b": r5(bot_d_b),
                "fpcl_idx": None, "fjc_idx": None,
                "callout": {"text": "output: '0'", "ok": False, "xy": [0.2, 0.78], "xybox": [5.8, 1.30]},
            },
        ],
    }


def _normalize(d: dict) -> dict:
    m = len(d["x_dense"])
    if m < 4:
        raise ValueError("x_dense must contain at least 4 grid points")
    if len(d["top_panels"]) != 2:
        raise ValueError(f"top_panels must contain 2 panel specs, got {len(d['top_panels'])}")
    if len(d["outcome_panels"]) != 4:
        raise ValueError(f"outcome_panels must contain 4 panel specs, got {len(d['outcome_panels'])}")
    for group_name in ("top_panels", "outcome_panels"):
        for idx, p in enumerate(d[group_name]):
            for key in ("series_a", "series_b"):
                arr = np.asarray(p.get(key), dtype=float)
                if arr.ndim != 2 or arr.shape[1] != m:
                    raise ValueError(f"{group_name}[{idx}].{key} must have shape (L, {m}), got {arr.shape}")
    if d.get("legend_labels") is not None and len(d["legend_labels"]) != 4:
        raise ValueError("legend_labels must contain 4 labels")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def draw(data=None):
    """Perspective dual-series ridge waterfall overview with 4 outcome regimes."""
    d = adapt_data(data)
    x_dense = np.asarray(d["x_dense"], dtype=float)
    x_labs_full = list(d["x_labels_full"])
    x_labs_compact = list(d["x_labels_compact"])
    true_idx = int(d["true_idx"])

    w = style.venue_width()
    fig = plt.figure(figsize=(w, round(w * 0.70, 2)))
    gs_outer = fig.add_gridspec(3, 1, height_ratios=[1.42, 0.20, 1.06], hspace=0.06)
    gs_top = gs_outer[0].subgridspec(1, 3, width_ratios=[1.02, 1.56, 1.56], wspace=0.08)
    gs_mid = gs_outer[1]
    gs_bot = gs_outer[2].subgridspec(1, 4, wspace=0.08)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.06, top=0.96)

    # ---- Top-left: dashed code-task card + 4-row semantic legend ----
    ax_card = fig.add_subplot(gs_top[0, 0])
    style.no_grid(ax_card, facecolor="white")
    ax_card.set_axis_off()
    ax_card.set_xlim(0.0, 10.0)
    ax_card.set_ylim(0.0, 10.0)

    ax_card.add_patch(FancyBboxPatch(
        (0.3, 4.75), 9.4, 4.95,
        boxstyle="round,pad=0.18,rounding_size=0.35",
        facecolor=style.THEME["region_alt"], edgecolor=style.MID,
        linestyle="--", linewidth=0.9, zorder=1,
    ))
    ax_card.text(0.8, 9.25, d.get("task_title", "Task:"), ha="left", va="top", fontsize=7.0,
                 fontweight="bold", color=style.INK)
    ax_card.text(0.8, 8.20, d.get("task_code", ""), ha="left", va="top", fontsize=6.6,
                 fontfamily="DejaVu Sans Mono", color=style.INK, linespacing=1.35)

    leg_labs = d.get("legend_labels") or [
        "Probing", "CSD", "FPCL: First Probing\nCorrect Layer", "FJC: First Joint\nCorrect Layer"
    ]
    leg_items = [
        (style.BLUE, leg_labs[0], style.INK, False),
        (style.ORANGE, leg_labs[1], style.INK, False),
        ("#146c2e", leg_labs[2], "#146c2e", True),
        ("#b91c1c", leg_labs[3], "#b91c1c", True),
    ]
    y_rows = [3.85, 2.85, 1.72, 0.48]
    for yl, (col, txt, tcol, is_mile) in zip(y_rows, leg_items):
        if not is_mile:
            ax_card.add_patch(FancyBboxPatch(
                (0.35, yl - 0.28), 1.05, 0.56,
                boxstyle="round,pad=0.02,rounding_size=0.10",
                facecolor=col, edgecolor=style.INK, lw=0.55,
            ))
            ax_card.text(1.70, yl, f": {txt}", ha="left", va="center", fontsize=6.8, color=tcol)
        else:
            ax_card.plot([0.35, 1.40], [yl, yl], color=col, ls="--", lw=1.15)
            ax_card.text(1.70, yl, txt, ha="left", va="center", fontsize=6.5,
                         fontweight="bold", fontstyle="italic", color=tcol, linespacing=1.15)

    # ---- Top-center & Top-right main 3D waterfalls ----
    for idx_t, spec in enumerate(d["top_panels"]):
        ax_t = fig.add_subplot(gs_top[0, idx_t + 1])
        charts.ridge_waterfall_3d(
            ax_t, x_dense,
            np.asarray(spec["series_a"], dtype=float),
            np.asarray(spec["series_b"], dtype=float),
            x_labels=x_labs_full, true_idx=true_idx,
            fpcl_idx=spec.get("fpcl_idx"), fjc_idx=spec.get("fjc_idx"),
            fjc_label=spec.get("fjc_label", "FJC"),
            stage_rail=True, stage_labels=tuple(spec.get("stage_labels", ("Pre-Brewing", "Brewing"))),
            deeper_arrow=bool(spec.get("deeper_arrow", idx_t == 0)),
            ylabel="Probability", xlabel="Answer Class",
            right_ylabel=bool(spec.get("right_ylabel", idx_t == 1)),
            dx_step=0.22, dy_step=0.068, n_grad_bands=12, fontsize=7.0,
        )

    # ---- Middle connector strip: 4 crisp downward branching arrows ----
    ax_mid = fig.add_subplot(gs_mid)
    style.no_grid(ax_mid, facecolor="white")
    ax_mid.set_axis_off()
    ax_mid.set_xlim(0.0, 1.0)
    ax_mid.set_ylim(0.0, 1.0)
    arrow_pairs = [
        ((0.40, 0.92), (0.14, 0.10)),
        ((0.48, 0.92), (0.38, 0.10)),
        ((0.72, 0.92), (0.62, 0.10)),
        ((0.80, 0.92), (0.86, 0.10)),
    ]
    for p0, p1 in arrow_pairs:
        ax_mid.add_patch(FancyArrowPatch(
            p0, p1, arrowstyle="-|>", color=style.INK, lw=1.15, mutation_scale=9.5,
        ))

    # ---- Bottom 4 outcome waterfalls ----
    for idx_b, spec in enumerate(d["outcome_panels"]):
        ax_b = fig.add_subplot(gs_bot[0, idx_b])
        callout = spec.get("callout")
        if callout is not None:
            callout = dict(
                text=str(callout["text"]),
                ok=bool(callout.get("ok", True)),
                xy=tuple(float(v) for v in callout["xy"]),
                xybox=tuple(float(v) for v in callout["xybox"]),
            )
        charts.ridge_waterfall_3d(
            ax_b, x_dense,
            np.asarray(spec["series_a"], dtype=float),
            np.asarray(spec["series_b"], dtype=float),
            x_labels=x_labs_compact, true_idx=true_idx,
            fpcl_idx=spec.get("fpcl_idx"), fjc_idx=spec.get("fjc_idx"),
            callout=callout,
            ylabel="" if idx_b > 0 else "Prob.",
            xlabel="",
            dx_step=0.20, dy_step=0.062, n_grad_bands=10, fontsize=6.6,
        )
        ax_b.set_title(spec["title"], fontsize=7.6, pad=2, color=style.INK)

    first_front = np.asarray(d["outcome_panels"][0]["series_a"], dtype=float)[-1]
    peak_x = style.r_half(float(x_dense[int(np.argmax(first_front))]), 1)
    stats = {
        "n_top_panels": len(d["top_panels"]),
        "n_outcome_panels": len(d["outcome_panels"]),
        "resolved_front_peak_x": peak_x,
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
