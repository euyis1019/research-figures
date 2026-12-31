"""Atomic, composable ax-level chart primitives for research-figures (v0.7).

Pure Matplotlib + NumPy (no seaborn/scipy runtime requirement), theme-aware across
`warm`, `cool`, and Brewing `white`, and built for 0-raster vector PDF/SVG export
with WCAG 2.1 AA text contrast. Every function draws directly onto a caller-provided
`ax` so templates can be standalone single-panel figures OR freely composed in rows/grids.
"""
from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm, to_hex, to_rgb, to_rgba
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, AnnotationBbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import Circle, FancyArrowPatch, Patch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath
import matplotlib.ticker as mticker

if __package__:
    from . import style
else:
    import style

_REF_DASH = (0, (2.2, 1.8))
_REV_DASH = (0, (1.2, 1.5))


# ------------------------------------------------------ 1. dumbbell_matrix ----
def dumbbell_matrix(
    ax,
    models,
    segments,
    *,
    groups=None,
    summary_row=None,
    ref_row=None,
    iqr=None,
    ref_iqr=None,
    colors=None,
    xlim: tuple[float, float] = (-4.0, 104.0),
    xticks=(0, 25, 50, 75, 100),
    show_ylabels: bool = True,
    band_height: float = 0.50,
) -> dict:
    """Draw a model x milestone interval/dumbbell matrix with optional summary & isolated ref row."""
    n_core = len(models)
    if len(segments) != n_core:
        raise ValueError("models and segments must have equal length")
    if iqr is not None and len(iqr) != n_core:
        raise ValueError("iqr length must match models length")

    c_a, c_d, c_b = (style.PURPLE, style.GOLD, style.TEAL) if colors is None else colors
    rows = [(m, tuple(float(v) for v in seg), False, False, iqr[i] if iqr is not None else None)
            for i, (m, seg) in enumerate(zip(models, segments))]
    if summary_row is not None:
        s_lab, s_seg = summary_row
        rows.append((str(s_lab), tuple(float(v) for v in s_seg), True, False, None))
    if ref_row is not None:
        r_lab, r_seg = ref_row
        rows.append((str(r_lab), tuple(float(v) for v in r_seg), False, True, ref_iqr))

    n_total = len(rows)
    if groups:
        for gi, (_, i0, i1) in enumerate(groups):
            if gi % 2 == 1:
                ax.axhspan(i0 - 0.5, i1 - 0.5, color=style.THEME["row_alt"], alpha=0.95, lw=0, zorder=0)

    def _draw_one(yi: float, a: float, d: float, b: float, row_iqr, is_sum: bool, is_ref: bool):
        h = band_height * (1.12 if is_sum else 1.0)
        if d > a:
            ax.add_patch(Rectangle((a, yi - h / 2.0), d - a, h, fc=style.BAND1, ec="none", zorder=1))
        elif d < a:
            ax.plot([d, a], [yi - h / 2.0 - 0.12] * 2, color=style.GOLD_DEEP, lw=1.1, ls=_REV_DASH, zorder=4)
        st_x = max(a, d)
        if b > st_x:
            ax.add_patch(Rectangle((st_x, yi - h / 2.0), b - st_x, h, fc=style.BAND2, ec="none", zorder=1))
        if is_ref or is_sum:
            left = min(a, d)
            ax.add_patch(Rectangle(
                (left, yi - h / 2.0), max(b - left, 1e-6), h,
                fc="none",
                ec=style.GRAY if is_ref else style.NAVY,
                lw=0.85 if is_ref else 1.0,
                ls=_REF_DASH if is_ref else "-",
                zorder=2,
            ))
        if row_iqr is not None:
            qa, qb = row_iqr
            wy = yi + h / 2.0 + 0.14
            for (lo, hi), col in ((qa, c_a), (qb, c_b)):
                ax.plot([lo, hi], [wy, wy], color=col, lw=0.75, zorder=3)
                for xx in (lo, hi):
                    ax.plot([xx, xx], [wy - 0.08, wy + 0.08], color=col, lw=0.75, zorder=3)
        mark = style.hollow_dot if is_ref else style.dot
        scale = 1.12 if is_sum else 1.0
        for x, col, mk, base_ms in ((a, c_a, "o", 4.4), (d, c_d, "D", 4.0), (b, c_b, "s", 4.1)):
            ax.plot(x, yi, **mark(col, marker=mk, ms=base_ms * scale, mew=1.05 if is_ref else 0.6, zorder=5))

    for yi, (_, (a, d, b), is_sum, is_ref, row_iqr) in enumerate(rows):
        if is_sum:
            ax.axhspan(yi - 0.48, yi + 0.48, color=style.THEME["row_sum"], alpha=0.95, lw=0, zorder=0)
            ax.axhline(yi - 0.5, color=style.MID, lw=0.7, zorder=2)
        if is_ref:
            ax.axhline(yi - 0.5, color=style.MID, lw=0.8, ls=style.DASH_S, zorder=2)
        _draw_one(float(yi), a, d, b, row_iqr, is_sum, is_ref)

    ax.set_xlim(*xlim)
    if xticks is not None:
        ax.set_xticks(list(xticks))
    ax.set_ylim(n_total - 0.45, -0.55)
    ax.set_yticks(range(n_total))
    if show_ylabels:
        ax.set_yticklabels([r[0] for r in rows], fontsize=7.4)
        if summary_row is not None:
            s_idx = n_core
            ax.get_yticklabels()[s_idx].set_fontstyle("italic")
            ax.get_yticklabels()[s_idx].set_color(style.NAVY)
    else:
        ax.set_yticklabels([])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, pad=3.0)

    core_arr = np.asarray(segments, dtype=float)
    gaps = core_arr[:, 2] - core_arr[:, 0]
    return dict(
        mean_gap=style.r_half(float(gaps.mean()), 2),
        n_before=int((gaps > 0).sum()),
        n_reverse=int((core_arr[:, 1] < core_arr[:, 0]).sum()),
        n_core=n_core,
    )


# ------------------------------------------------------ 2. recovery_curves ----
def recovery_curves(
    ax,
    ks,
    series,
    *,
    x_labels=None,
    highlight_idx: int | None = None,
    plateau_span: tuple[float, float] | None = None,
    traces=None,
    events=None,
    show_zero: bool = True,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> dict:
    """Plot rank/budget recovery curves with optional IQR bands, spaghetti traces, events & isolated ref."""
    xs = np.asarray(ks, dtype=float)
    markers = ("o", "^", "s", "D", "v")
    handles = []

    if plateau_span is not None:
        ax.axvspan(plateau_span[0], plateau_span[1], color=style.PALE_TEAL, alpha=0.42, lw=0, zorder=0)
    if show_zero:
        ax.axhline(0.0, color=style.MID, lw=0.75, zorder=1)

    for idx, spec in enumerate(series):
        mean = np.asarray(spec["mean"], dtype=float)
        if mean.shape != xs.shape:
            raise ValueError(f"Series {spec.get('label')!r} shape {mean.shape} != ks shape {xs.shape}")
        col = spec.get("color", style.CYCLE[idx % len(style.CYCLE)])
        mk = spec.get("marker", markers[idx % len(markers)])
        lab = spec.get("label")

        # Optional per-series spaghetti traces (from spec["traces"] or top-level traces[idx])
        s_traces = spec.get("traces")
        if s_traces is None and traces is not None and idx < len(traces):
            s_traces = traces[idx]
        if s_traces is not None:
            for tr in s_traces:
                if isinstance(tr, tuple) and len(tr) == 2:
                    tx, ty = np.asarray(tr[0], dtype=float), np.asarray(tr[1], dtype=float)
                else:
                    ty = np.asarray(tr, dtype=float)
                    tx = xs[:len(ty)]
                ax.plot(tx, ty, color=col, lw=0.65, alpha=0.20, label="_nolegend_", zorder=1.5)

        if "lo" in spec and "hi" in spec:
            ax.fill_between(
                xs,
                np.asarray(spec["lo"], dtype=float),
                np.asarray(spec["hi"], dtype=float),
                color=col, alpha=0.16, lw=0, zorder=2,
            )
        if "ref" in spec and spec["ref"] is not None:
            ref = np.asarray(spec["ref"], dtype=float)
            ax.plot(xs, ref, color=col, lw=1.05, ls=_REF_DASH, zorder=3)
            ax.plot(xs, ref, **style.hollow_dot(col, marker=mk, ms=3.9, mew=0.9, zorder=3.5))

        (line,) = ax.plot(xs, mean, color=col, lw=1.75, zorder=4, label=lab)
        ax.plot(xs, mean, **style.dot(col, marker=mk, ms=4.3, mew=0.65, zorder=4.5))
        handles.append(line)

    if events:
        y0, y1 = ax.get_ylim()
        for ev in events:
            ex, elab = float(ev[0]), str(ev[1])
            ax.axvline(ex, color=style.INK2, lw=0.8, ls=style.DASH_S, zorder=2.5)
            ax.text(
                ex, y1 - 0.04 * (y1 - y0), f" {elab}",
                ha="left", va="top", fontsize=6.6, color=style.INK2,
                bbox=style.bb(), zorder=5.5,
            )

    if x_labels is not None:
        ax.set_xticks(xs)
        ax.set_xticklabels([str(v) for v in x_labels])
        if highlight_idx is not None and 0 <= highlight_idx < len(x_labels):
            tl = ax.get_xticklabels()[highlight_idx]
            tl.set_fontweight("bold")
            tl.set_color(style.TEAL_DEEP)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return dict(handles=handles, x=xs)


# ------------------------------------------------------ 3. alluvial_ribbon ----
def _cubic_bez_pts(x1: float, y1: float, x2: float, y2: float):
    return [(x1 + 0.42 * (x2 - x1), y1), (x1 + 0.58 * (x2 - x1), y2), (x2, y2)]


def _bez_y_at_x(x_l: float, y_l: float, x_r: float, y_r: float, x_query: float) -> float:
    controls = np.array([(x_l, y_l), *_cubic_bez_pts(x_l, y_l, x_r, y_r)], dtype=float)
    lo, hi = 0.0, 1.0
    for _ in range(32):
        t = 0.5 * (lo + hi)
        u = 1.0 - t
        xt = (u**3) * controls[0, 0] + 3 * (u**2) * t * controls[1, 0] + 3 * u * (t**2) * controls[2, 0] + (t**3) * controls[3, 0]
        if xt < x_query:
            lo = t
        else:
            hi = t
    t = 0.5 * (lo + hi)
    u = 1.0 - t
    return float((u**3) * controls[0, 1] + 3 * (u**2) * t * controls[1, 1] + 3 * u * (t**2) * controls[2, 1] + (t**3) * controls[3, 1])


def alluvial_ribbon(
    ax,
    left_shares,
    right_shares,
    labels,
    *,
    colors=None,
    alphas=None,
    text_colors=None,
    left_title: str = "Left share",
    right_title: str = "Right share",
    right_sublabels=None,
    min_interior_share: float = 8.0,
    fontsize: float = 7.0,
) -> dict:
    """Draw a pure-vector cubic Bezier alluvial / share-redistribution diagram on `ax`."""
    ls_arr = np.asarray(left_shares, dtype=float)
    rs_arr = np.asarray(right_shares, dtype=float)
    n = len(labels)
    if ls_arr.shape != (n,) or rs_arr.shape != (n,):
        raise ValueError("left_shares, right_shares, and labels must have equal length")
    if np.any(ls_arr < 0) or np.any(rs_arr < 0) or ls_arr.sum() <= 0 or rs_arr.sum() <= 0:
        raise ValueError("Shares must be non-negative with positive sum")

    ls_pct = 100.0 * ls_arr / ls_arr.sum()
    rs_pct = 100.0 * rs_arr / rs_arr.sum()

    default_cols = [style.BLUE, style.SLATE, style.ORANGE, style.LIGHT, style.TEAL, style.PURPLE]
    default_alphas = [0.24, 0.18, 0.26, 0.55, 0.22, 0.22]
    default_tcols = [style.BLUE_DEEP, style.SLATE_DARK, style.ORANGE_DEEP, style.INK2, style.TEAL_DEEP, style.PURPLE_DEEP]
    cols = [default_cols[i % len(default_cols)] for i in range(n)] if colors is None else list(colors)
    alphs = [default_alphas[i % len(default_alphas)] for i in range(n)] if alphas is None else list(alphas)
    tcols = [default_tcols[i % len(default_tcols)] for i in range(n)] if text_colors is None else list(text_colors)

    style.no_grid(ax, facecolor=style.THEME["face"])
    ax.set_axis_off()
    x_l, x_r = 2.0, 7.2
    bar_w = 0.26
    top_y, span_y = 92.0, 82.0
    lev_l = top_y - np.cumsum(np.r_[0.0, ls_pct]) * span_y / 100.0
    lev_r = top_y - np.cumsum(np.r_[0.0, rs_pct]) * span_y / 100.0

    bg_face = style.THEME["face"]
    for i in range(n):
        y0, y1 = lev_l[i], lev_l[i + 1]
        z0, z1 = lev_r[i], lev_r[i + 1]
        verts = [(x_l, y0), *_cubic_bez_pts(x_l, y0, x_r, z0),
                 (x_r, z1), *_cubic_bez_pts(x_r, z1, x_l, y1), (x_l, y0)]
        codes = [MPath.MOVETO, *[MPath.CURVE4] * 3, MPath.LINETO, *[MPath.CURVE4] * 3, MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(verts, codes), fc=cols[i], alpha=alphs[i], ec="none", zorder=2))
        ax.add_patch(Rectangle((x_l - bar_w, y1), bar_w, y0 - y1, fc=cols[i], ec="none", zorder=4))
        ax.add_patch(Rectangle((x_r, z1), bar_w, z0 - z1, fc=cols[i], ec="none", zorder=4))
        if i > 0:
            ax.add_patch(PathPatch(MPath(verts[:4], codes[:4]), fc="none", ec=bg_face, lw=0.85, zorder=3))

    ax.text(x_l - 0.1, 97.5, left_title, ha="center", va="center", fontsize=fontsize + 0.4,
            fontweight="bold", color=style.INK)
    ax.text(x_r + 0.1, 97.5, right_title, ha="center", va="center", fontsize=fontsize + 0.4,
            fontweight="bold", color=style.INK)

    l_mids = 0.5 * (lev_l[:-1] + lev_l[1:])
    r_mids = 0.5 * (lev_r[:-1] + lev_r[1:])
    min_gap = 12.5 if right_sublabels is not None else 9.5
    l_pos = style.repel(l_mids, min_gap=9.5, bounds=(12.0, 90.0))
    r_pos = style.repel(r_mids, min_gap=min_gap, bounds=(13.0, 89.0))

    for i in range(n):
        tc = tcols[i]
        if style.wcag_contrast_ratio(tc, bg_face) < 4.5:
            tc = style.INK
        if abs(l_pos[i] - l_mids[i]) > 1.0:
            ax.plot([x_l - bar_w - 0.06, x_l - bar_w - 0.30], [l_mids[i], l_pos[i]], color=tc, lw=0.65)
        ax.text(x_l - bar_w - 0.36, l_pos[i], style.fmt_pct(ls_pct[i], 1),
                ha="right", va="center", fontsize=fontsize, fontweight="bold", color=tc)

        if abs(r_pos[i] - r_mids[i]) > 1.0:
            ax.plot([x_r + bar_w + 0.06, x_r + bar_w + 0.30], [r_mids[i], r_pos[i]], color=tc, lw=0.65)
        r_txt = style.fmt_pct(rs_pct[i], 1)
        if right_sublabels is not None and right_sublabels[i]:
            r_txt = f"{r_txt}\n{right_sublabels[i]}"
        ax.text(x_r + bar_w + 0.36, r_pos[i], r_txt,
                ha="left", va="center", fontsize=fontsize, fontweight="bold", color=tc, linespacing=1.15)

        if max(ls_pct[i], rs_pct[i]) >= min_interior_share:
            cand_xs = np.linspace(x_l + 1.0, x_r - 1.0, 17)
            heights = [
                _bez_y_at_x(x_l, lev_l[i], x_r, lev_r[i], cx)
                - _bez_y_at_x(x_l, lev_l[i + 1], x_r, lev_r[i + 1], cx)
                for cx in cand_xs
            ]
            best_idx = int(np.argmax(heights))
            if heights[best_idx] >= 8.5:
                bx = float(cand_xs[best_idx])
                y_hi = _bez_y_at_x(x_l, lev_l[i], x_r, lev_r[i], bx)
                y_lo = _bez_y_at_x(x_l, lev_l[i + 1], x_r, lev_r[i + 1], bx)
                ic = tc
                if style.wcag_contrast_ratio(ic, cols[i], bg_alpha=alphs[i], base=bg_face) < 4.5:
                    ic = style.contrast_text(cols[i], base=bg_face)
                ax.text(bx, 0.5 * (y_hi + y_lo), str(labels[i]),
                        ha="center", va="center", fontsize=fontsize, fontweight="bold", color=ic, zorder=6)

    ax.set_xlim(0.0, 10.2)
    ax.set_ylim(2.0, 102.0)
    ratios = np.divide(rs_pct, np.where(ls_pct > 0, ls_pct, np.nan))
    return dict(left_pct=ls_pct, right_pct=rs_pct, ratios=ratios)


# ------------------------------------------------------ 4. crossing_curves ----
def crossing_curves(
    ax,
    x,
    y1,
    y2,
    *,
    y1_ci=None,
    y2_ci=None,
    x_labels=None,
    label1: str | None = None,
    label2: str | None = None,
    color1: str | None = None,
    color2: str | None = None,
    marker1: str = "o",
    marker2: str = "s",
    mark_crossing: bool = True,
    show_endpoints: bool = False,
    fmt: str = "{:+.2f}",
    fontsize: float = 7.0,
) -> dict:
    """Plot two opposing/crossing curves with optional 95% CI bands and exact intersection ring."""
    xs = np.asarray(x, dtype=float)
    a1 = np.asarray(y1, dtype=float)
    a2 = np.asarray(y2, dtype=float)
    if not (xs.shape == a1.shape == a2.shape):
        raise ValueError("x, y1, and y2 must have matching shapes")

    c1 = style.PURPLE if color1 is None else color1
    c2 = style.GOLD if color2 is None else color2
    ink1 = style.PURPLE_DEEP if color1 is None else color1
    ink2 = style.GOLD_DEEP if color2 is None else color2

    for vals, ci, col, mk, lab in ((a1, y1_ci, c1, marker1, label1), (a2, y2_ci, c2, marker2, label2)):
        if ci is not None:
            ci_arr = np.asarray(ci, dtype=float)
            ax.fill_between(xs, vals - ci_arr, vals + ci_arr, color=col, alpha=0.18, lw=0, zorder=2)
        ax.plot(xs, vals, color=col, lw=1.8, zorder=3, label=lab)
        ax.plot(xs, vals, **style.dot(col, marker=mk, ms=4.2, mew=0.6, zorder=4))

    diff = a1 - a2
    crossing = None
    for i in range(len(xs) - 1):
        d0, d1 = diff[i], diff[i + 1]
        if d0 == 0.0:
            crossing = (float(xs[i]), float(a1[i]))
            break
        if d0 * d1 < 0.0:
            frac = abs(d0) / (abs(d0) + abs(d1))
            cx = float(xs[i] + frac * (xs[i + 1] - xs[i]))
            cy = float(a1[i] + frac * (a1[i + 1] - a1[i]))
            crossing = (cx, cy)
            break

    if mark_crossing and crossing is not None:
        ax.plot(crossing[0], crossing[1], "o", ms=7.0, mfc="none", mec=style.INK, mew=1.1, zorder=5)

    if show_endpoints:
        span = float(max(a1.max(), a2.max()) - min(a1.min(), a2.min())) or 1.0
        dy = 0.08 * span
        for xi, ha in ((0, "left"), (-1, "right")):
            s1 = 1.0 if a1[xi] >= a2[xi] else -1.0
            s2 = -s1
            for val, sgn, ink in ((a1[xi], s1, ink1), (a2[xi], s2, ink2)):
                txt = style.fmt_num(val, nd=2, sign=("+" in fmt)) if "f" in fmt else fmt.format(val)
                ax.text(
                    xs[xi], val + sgn * dy, txt,
                    ha=ha, va="bottom" if sgn > 0 else "top",
                    fontsize=fontsize, fontweight="bold", color=ink,
                    bbox=style.bb(), zorder=6,
                )

    if x_labels is not None:
        ax.set_xticks(xs)
        ax.set_xticklabels([str(v) for v in x_labels])
    return dict(crossing=crossing)


# ------------------------------------------------------ 5. polarity_dumbbell ----
def polarity_dumbbell(
    ax,
    labels,
    neg_vals,
    pos_vals,
    *,
    neg_ci=None,
    pos_ci=None,
    ref_idx: int | None = None,
    group_seps=None,
    neg_color: str | None = None,
    pos_color: str | None = None,
    neg_label: str | None = None,
    pos_label: str | None = None,
    zero_line: bool = True,
) -> dict:
    """Draw paired zero-crossing polarity dumbbells with translucent 95% CIs and optional ref isolation."""
    n = len(labels)
    nv = np.asarray(neg_vals, dtype=float)
    pv = np.asarray(pos_vals, dtype=float)
    if not (nv.shape == pv.shape == (n,)):
        raise ValueError("labels, neg_vals, and pos_vals must have equal length")

    nc = style.PURPLE if neg_color is None else neg_color
    pc = style.GOLD if pos_color is None else pos_color
    nci = None if neg_ci is None else np.asarray(neg_ci, dtype=float)
    pci = None if pos_ci is None else np.asarray(pos_ci, dtype=float)

    if group_seps:
        for gy in group_seps:
            ax.axhline(gy, color=style.THEME["grid"], lw=0.8, zorder=0)
    if zero_line:
        ax.axvline(0.0, color=style.INK, lw=0.85, zorder=2)

    for i in range(n):
        is_ref = ref_idx is not None and i == ref_idx
        if is_ref and i > 0:
            ax.axhline(i - 0.5, color=style.MID, lw=0.8, ls=style.DASH_S, zorder=1)
        ax.plot(
            [nv[i], pv[i]], [i, i],
            color=style.MID if is_ref else style.LIGHT,
            lw=1.1, ls=_REF_DASH if is_ref else "-", zorder=1,
        )
        mark = style.hollow_dot if is_ref else style.dot
        for val, ci_arr, col, mk, lab in (
            (nv[i], nci, nc, "o", neg_label),
            (pv[i], pci, pc, "s", pos_label),
        ):
            if ci_arr is not None:
                h = float(ci_arr[i])
                ax.plot([val - h, val + h], [i, i], color=col, lw=3.0, alpha=0.40,
                        solid_capstyle="butt", zorder=2.5)
            use_lab = lab if (i == 0 and lab) else None
            ax.plot(val, i, **mark(col, marker=mk, ms=4.5, mew=1.05 if is_ref else 0.65,
                                   label=use_lab, zorder=4))

    ax.set_yticks(range(n))
    ax.set_yticklabels([str(v) for v in labels], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_ylim(n - 0.45, -0.55)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, pad=3.0)

    core_idx = [i for i in range(n) if i != ref_idx]
    if nci is not None and pci is not None:
        n_opp = sum(nv[i] + nci[i] < 0.0 < pv[i] - pci[i] for i in core_idx)
    else:
        n_opp = sum(nv[i] < 0.0 < pv[i] for i in core_idx)
    return dict(n_opposite=int(n_opp), n_core=len(core_idx))


# ------------------------------------------------------ 6. area_product_panel ----
def area_product_panel(
    ax,
    M,
    q,
    *,
    titles=None,
    target_label: str = "Target",
    rival_label: str = "Rival",
    other_label: str = "Other",
    show_arrow: bool = True,
    fontsize: float = 7.0,
) -> dict:
    """Draw unit-area `P = M x q` probability square decomposition(s) directly on `ax`."""
    m_arr = np.atleast_1d(np.asarray(M, dtype=float))
    q_arr = np.atleast_1d(np.asarray(q, dtype=float))
    if m_arr.shape != q_arr.shape or m_arr.ndim != 1 or m_arr.size not in (1, 2):
        raise ValueError("M and q must be scalars or 1-2 element 1D sequences of equal length")
    if np.any((m_arr <= 0) | (m_arr > 1)) or np.any((q_arr <= 0) | (q_arr > 1)):
        raise ValueError("M and q must lie in (0, 1]")

    k = m_arr.size
    style.no_grid(ax, facecolor=style.THEME["face"])
    ax.set_axis_off()
    ax.set_aspect("equal", adjustable="box")

    gap = 0.45
    starts = [0.0] if k == 1 else [0.0, 1.0 + gap]
    target_fill = style.BLUE if style.wcag_contrast_ratio("white", style.BLUE) >= 4.5 else style.BLUES[2]
    probs = []
    for idx, (x0, mv, qv) in enumerate(zip(starts, m_arr, q_arr)):
        pv = float(mv * qv)
        rv = float(mv * (1.0 - qv))
        probs.append(pv)
        ax.add_patch(Rectangle((x0, 0.0), mv, qv, fc=target_fill, ec="none", zorder=2))
        ax.add_patch(Rectangle((x0, qv), mv, 1.0 - qv, fc=style.PALE_ORANGE, ec="none", zorder=2))
        if mv < 1.0:
            ax.add_patch(Rectangle((x0 + mv, 0.0), 1.0 - mv, 1.0, fc=style.TRACK, ec="none", zorder=2))
        ax.add_patch(Rectangle((x0, 0.0), 1.0, 1.0, fc="none", ec=style.INK, lw=0.85, zorder=4))
        ax.plot([x0 + mv, x0 + mv], [0.0, 1.0], color=style.PURPLE, lw=1.2, zorder=4)
        ax.plot([x0, x0 + mv], [qv, qv], color=style.GOLD, lw=1.2, zorder=4)

        if mv >= 0.25 and qv >= 0.22:
            ax.text(x0 + 0.5 * mv, 0.5 * qv, target_label, ha="center", va="center",
                    fontsize=fontsize, fontweight="bold", color=style.contrast_text(target_fill), zorder=5)
        if mv >= 0.25 and (1.0 - qv) >= 0.24:
            ax.text(x0 + 0.5 * mv, qv + 0.5 * (1.0 - qv), f"{rival_label}\n{style.fmt_pct(100 * rv, 0)}",
                    ha="center", va="center", fontsize=fontsize - 0.3, fontweight="bold",
                    color=style.ORANGE_DEEP, linespacing=1.1, zorder=5)
        if idx == 0 and (1.0 - mv) >= 0.28:
            ax.text(x0 + mv + 0.5 * (1.0 - mv), 0.5, other_label, ha="center", va="center",
                    fontsize=fontsize - 0.3, color=style.INK, zorder=5)

        if titles is not None and idx < len(titles):
            ax.text(x0 + 0.5, 1.08, str(titles[idx]), ha="center", va="bottom",
                    fontsize=fontsize + 0.3, fontweight="bold", color=style.NAVY)
        ax.text(x0 + 0.5, -0.10, f"M={style.fmt_pct(100 * mv, 0)}, q={style.fmt_pct(100 * qv, 0)}",
                ha="center", va="top", fontsize=fontsize - 0.3, color=style.INK2)
        ax.text(x0 + 0.5, -0.25, f"P = {style.fmt_pct(100 * pv, 0)}",
                ha="center", va="top", fontsize=fontsize + 0.2, fontweight="bold", color=style.BLUE_DEEP)

    if k == 2 and show_arrow:
        ax.add_patch(FancyArrowPatch(
            (1.06, 0.5), (1.0 + gap - 0.06, 0.5),
            arrowstyle="-|>", color=style.NAVY, mutation_scale=10.0, lw=1.2, zorder=5,
        ))

    ax.set_xlim(-0.08, starts[-1] + 1.08)
    ax.set_ylim(-0.42, 1.24)
    return dict(probs=probs)


# ------------------------------------------------------ 7. state_raster ----
def state_raster(
    ax,
    tracks,
    *,
    state_colors=None,
    state_heights=None,
    x_start: int = 1,
    y_start: int = 1,
    xlabel: str | None = "Layer",
    ylabel: str | None = "Item",
) -> dict:
    """Draw a multi-trajectory pure-vector `broken_barh` discrete state raster."""
    arr = np.asarray(tracks, dtype=int)
    if arr.ndim != 2:
        raise ValueError(f"tracks must be 2D (n_items, n_steps), got shape {arr.shape}")
    n_items, n_steps = arr.shape
    colors = {1: style.GOLD, 2: style.BLUE} if state_colors is None else dict(state_colors)
    heights = {1: 0.44, 2: 0.84} if state_heights is None else dict(state_heights)

    style.no_grid(ax, facecolor=style.THEME["face"])
    counts = {s: 0 for s in colors}
    for row_idx, row in enumerate(arr):
        y_val = y_start + row_idx
        for state_val, col in colors.items():
            h = float(heights.get(state_val, 0.7))
            mask = (row == state_val).astype(int)
            edges = np.diff(mask, prepend=0, append=0)
            on = np.flatnonzero(edges == 1)
            off = np.flatnonzero(edges == -1)
            if on.size:
                runs = list(zip(x_start - 0.5 + on, off - on))
                ax.broken_barh(runs, (y_val - 0.5 * h, h), facecolors=col, edgecolors="none", zorder=2)
                counts[state_val] += int(mask.sum())

    ax.set_xlim(x_start - 0.5, x_start + n_steps - 0.5)
    ax.set_ylim(y_start + n_items - 0.5, y_start - 0.5)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return dict(n_items=n_items, n_steps=n_steps, state_counts=counts)


# ------------------------------------------------------ 8. group_slope ----
def group_slope(
    ax,
    x_labels,
    groups,
    *,
    colors=None,
    group_names=None,
    endpoint_colors=None,
    endpoint_markers=("o", "s"),
    line_alpha: float = 0.38,
    group_gap: float = 1.4,
    show_mean_ticks: bool = False,
) -> dict:
    """Draw faded individual paired trajectories behind bold group means."""
    n_groups = len(groups)
    if n_groups == 0:
        raise ValueError("groups must be non-empty")
    cols = [style.CYCLE[i % len(style.CYCLE)] for i in range(n_groups)] if colors is None else list(colors)
    ep_cols = (style.PURPLE, style.GOLD) if endpoint_colors is None else tuple(endpoint_colors)
    mk0, mk1 = endpoint_markers

    xs_pairs, means, deltas = [], [], []
    cursor = 0.0
    for gi, grp in enumerate(groups):
        arr = np.asarray(grp, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Each group must have shape (n_subjects, 2), got {arr.shape}")
        x0, x1 = cursor, cursor + 1.0
        xs_pairs.append((x0, x1))
        m = arr.mean(axis=0)
        means.append(m)
        deltas.append(float(m[1] - m[0]))

        col = cols[gi]
        ax.plot([x0, x1], arr.T, color=col, lw=0.75, alpha=line_alpha, zorder=2)
        ax.plot([x0, x1], m, color=col, lw=2.1, zorder=3,
                label=group_names[gi] if group_names is not None else None)
        ax.plot(x0, m[0], **style.dot(ep_cols[0], marker=mk0, ms=4.5, mew=0.7, zorder=4))
        ax.plot(x1, m[1], **style.dot(ep_cols[1], marker=mk1, ms=4.5, mew=0.7, zorder=4))
        cursor += 1.0 + group_gap

    ticks = [x for pair in xs_pairs for x in pair]
    if show_mean_ticks:
        tlabels = [style.fmt_num(v, 1) for m in means for v in m]
    else:
        base_labs = list(x_labels)
        tlabels = [base_labs[j % len(base_labs)] for _ in xs_pairs for j in range(2)]
    ax.set_xticks(ticks)
    ax.set_xticklabels(tlabels)
    ax.set_xlim(xs_pairs[0][0] - 0.55, xs_pairs[-1][1] + 0.55)
    ax.grid(axis="x", visible=False)
    return dict(means=np.asarray(means), deltas=np.asarray(deltas), xs=xs_pairs)


# ------------------------------------ 9. p_stars, sig_bracket, raincloud ----
def p_stars(p: float, *, ns: str = "ns") -> str:
    """Format a p-value as significance stars ('***', '**', '*', or `ns`)."""
    val = float(p)
    if not np.isfinite(val) or val < 0:
        raise ValueError(f"p-value must be finite and non-negative, got {p!r}")
    if val < 0.001:
        return "***"
    if val < 0.01:
        return "**"
    if val < 0.05:
        return "*"
    return ns


def sig_bracket(
    ax,
    x1: float,
    x2: float,
    y: float,
    label: str | None = "***",
    *,
    p: float | None = None,
    h: float | None = None,
    color: str | None = None,
    lw: float = 0.85,
    fontsize: float = 7.2,
    text_pad: float | None = None,
):
    """Draw a publication-style significance bracket between x1 and x2 at height y."""
    if p is not None and (label is None or label == "***"):
        label = p_stars(p)
    elif label is None:
        raise ValueError("Provide either `label` or `p` for sig_bracket()")
    y0, y1 = ax.get_ylim()
    span = abs(y1 - y0) or 1.0
    tick_h = 0.024 * span if h is None else float(h)
    pad = 0.012 * span if text_pad is None else float(text_pad)
    col = style.INK if color is None else color

    xs = [float(x1), float(x1), float(x2), float(x2)]
    ys = [float(y), float(y) + tick_h, float(y) + tick_h, float(y)]
    line, = ax.plot(xs, ys, color=col, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=5)
    txt = ax.text(
        0.5 * (float(x1) + float(x2)),
        float(y) + tick_h + pad,
        str(label),
        ha="center", va="bottom", fontsize=fontsize, color=col, zorder=6,
    )
    return line, txt


def _gaussian_kde_1d(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Silverman-bandwidth Gaussian KDE in pure NumPy."""
    n = len(samples)
    if n < 2:
        return np.zeros_like(grid)
    std = float(np.std(samples, ddof=1))
    iqr = float(np.subtract(*np.percentile(samples, [75, 25])))
    sigma = min(std, iqr / 1.34) if iqr > 0 else std
    if sigma <= 0:
        sigma = max(std, 1e-3)
    bw = max(0.9 * sigma * (n ** (-0.2)), 1e-4)
    diff = (grid[:, None] - samples[None, :]) / bw
    return np.exp(-0.5 * diff * diff).mean(axis=1) / (bw * np.sqrt(2.0 * np.pi))


def raincloud(
    ax,
    groups,
    positions=None,
    *,
    colors=None,
    width: float = 0.55,
    seed: int = 0,
    show_means: bool = True,
    jitter: float = 0.055,
    side: str = "right",
    mode: str = "raincloud",
) -> dict:
    """Draw a vector distribution plot (`mode='raincloud'|'violin'|'box'|'strip'`).

    Returns a summary dict with `medians`, `means`, `iqrs`, and `n` for STATS reporting.
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if mode not in ("raincloud", "violin", "box", "strip"):
        raise ValueError(f"mode must be 'raincloud', 'violin', 'box', or 'strip', got {mode!r}")
    arrays = [np.asarray(g, dtype=float) for g in groups]
    if not arrays:
        raise ValueError("groups must be non-empty")
    k = len(arrays)
    pos = np.arange(k, dtype=float) if positions is None else np.asarray(positions, dtype=float)
    if len(pos) != k:
        raise ValueError("positions length must match groups length")

    if colors is None:
        default_cycle = [style.REDS[0], style.REDS[1], style.GRAY, style.BLUES[1], style.BLUES[2]]
        colors = [default_cycle[i % len(default_cycle)] for i in range(k)]
    if len(colors) != k:
        raise ValueError("colors length must match groups length")

    rng = np.random.default_rng(seed)
    sign = 1.0 if side == "right" else -1.0
    cloud_w = 0.52 * width
    box_w = (0.34 if mode == "box" else 0.16) * width
    dot_offset = 0.0 if mode == "strip" else -sign * 0.24 * width

    medians, means, iqrs, counts = [], [], [], []
    for x0, vals, col in zip(pos, arrays, colors):
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            raise ValueError("Each group must contain at least one finite sample")
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        iqr = q3 - q1
        mean_val = float(np.mean(vals))
        lo_w = float(vals[vals >= q1 - 1.5 * iqr].min())
        hi_w = float(vals[vals <= q3 + 1.5 * iqr].max())

        medians.append(style.r_half(med, 3))
        means.append(style.r_half(mean_val, 3))
        iqrs.append(style.r_half(iqr, 3))
        counts.append(int(vals.size))

        if mode in ("raincloud", "violin"):
            pad = max(0.25 * (vals.max() - vals.min()), 1e-3)
            grid = np.linspace(vals.min() - pad, vals.max() + pad, 140)
            dens = _gaussian_kde_1d(vals, grid)
            dmax = float(dens.max())
            if dmax > 0:
                if mode == "raincloud":
                    scaled = (dens / dmax) * cloud_w
                    x_base = x0 + sign * 0.05 * width
                    verts = np.column_stack([
                        np.concatenate([[x_base], x_base + sign * scaled, [x_base]]),
                        np.concatenate([[grid[0]], grid, [grid[-1]]]),
                    ])
                else:
                    scaled = (dens / dmax) * (0.48 * width)
                    verts = np.column_stack([
                        np.concatenate([x0 - scaled, (x0 + scaled)[::-1]]),
                        np.concatenate([grid, grid[::-1]]),
                    ])
                ax.add_patch(Polygon(
                    verts, closed=True, facecolor=col, edgecolor=style.INK,
                    linewidth=0.65, alpha=0.45, zorder=2,
                ))

        if mode in ("raincloud", "violin", "box"):
            bw_use = 0.10 * width if mode == "violin" else box_w
            ax.plot([x0, x0], [lo_w, hi_w], color=style.INK, lw=0.9, zorder=3)
            ax.add_patch(Rectangle(
                (x0 - bw_use / 2.0, q1), bw_use, max(iqr, 1e-9),
                facecolor=col, edgecolor=style.INK, linewidth=0.8, alpha=0.92, zorder=4,
            ))
            ax.plot([x0 - bw_use / 2.0, x0 + bw_use / 2.0], [med, med], color="white", lw=1.25, zorder=5)

        if mode in ("raincloud", "strip"):
            j_use = jitter * (1.8 if mode == "strip" else 1.0)
            xj = x0 + dot_offset + rng.uniform(-j_use, j_use, size=vals.size)
            ax.scatter(
                xj, vals, s=11.0, color=col, alpha=0.72,
                edgecolors="white", linewidths=0.35, zorder=3,
            )
            if mode == "strip":
                ax.plot([x0 - 0.24 * width, x0 + 0.24 * width], [med, med], color=style.INK, lw=1.6, zorder=5)

        if show_means:
            ax.plot(
                x0, mean_val, marker="D", ms=4.0, color=style.INK,
                mec="white", mew=0.65, ls="none", zorder=6,
            )

    return dict(medians=medians, means=means, iqrs=iqrs, n=counts)


# ------------------------------------------------------ 10. forest_plot ----
def forest_plot(
    ax,
    labels,
    estimates,
    ci_low,
    ci_high,
    *,
    colors=None,
    ref: float = 0.0,
    ref_idx: int | None = None,
    group_bands=None,
    marker: str = "o",
    ms: float = 5.0,
    lw: float = 1.4,
    log_x: bool = False,
    show_values: bool = False,
    fmt_nd: int = 2,
):
    """Draw a horizontal effect-size forest plot with 95% CIs, optional `log_x`, `ref_idx` & `show_values`."""
    n = len(labels)
    est = np.asarray(estimates, dtype=float)
    lo = np.asarray(ci_low, dtype=float)
    hi = np.asarray(ci_high, dtype=float)
    if not (len(est) == len(lo) == len(hi) == n):
        raise ValueError("labels, estimates, ci_low, and ci_high must have equal length")

    y = np.arange(n, dtype=float)
    if colors is None:
        colors = [style.BLUE if e >= ref else style.RED for e in est]
    elif isinstance(colors, str):
        colors = [colors] * n

    if group_bands:
        band_col = style.THEME.get("row_alt", style.THEME.get("region_alt", "#edf2f7"))
        for r0, r1 in group_bands:
            ax.axhspan(r0 - 0.45, r1 + 0.45, color=band_col, alpha=0.85, lw=0, zorder=0)

    if log_x:
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(mticker.NullLocator())

    ax.axvline(ref, color=style.INK2, lw=0.95, ls=style.DASH_S, zorder=1)
    for i, (yi, e, l, h, col) in enumerate(zip(y, est, lo, hi, colors)):
        is_ref = ref_idx is not None and i == ref_idx
        if is_ref:
            if i > 0:
                ax.axhline(yi - 0.5, color=style.MID, lw=0.8, ls=style.DASH_S, zorder=1.5)
            rcol = style.NAVY if colors is None else col
            ax.plot([l, h], [yi, yi], color=rcol, lw=lw * 0.9, ls=_REF_DASH, zorder=3)
            ax.plot(e, yi, **style.hollow_dot(rcol, marker="D", ms=ms * 0.95, mew=1.05, zorder=4))
        else:
            ax.plot([l, h], [yi, yi], color=col, lw=lw, solid_capstyle="round", zorder=3)
            ax.plot(e, yi, **style.dot(col, marker=marker, ms=ms, mew=0.75, zorder=4))

    if show_values:
        xmin = float(min(lo.min(), ref))
        xmax = float(max(hi.max(), ref))
        if log_x and xmin > 0:
            x_txt = xmax * (xmax / xmin) ** 0.08
            ax.set_xlim(xmin / (xmax / xmin) ** 0.08, xmax * (xmax / xmin) ** 0.58)
        else:
            span = max(xmax - xmin, 1e-3)
            x_txt = xmax + 0.06 * span
            ax.set_xlim(xmin - 0.08 * span, xmax + 0.58 * span)
        for yi, e, l, h in zip(y, est, lo, hi):
            txt = f"{style.fmt_num(e, fmt_nd)} [{style.fmt_num(l, fmt_nd)}, {style.fmt_num(h, fmt_nd)}]"
            ax.text(x_txt, yi, txt, ha="left", va="center", fontsize=6.6, color=style.INK2, zorder=5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_ylim(n - 0.55, -0.55)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    return ax


# ------------------------------------------- 11. radar_axes & radar_plot ----
def radar_plot(
    ax,
    angles,
    values,
    *,
    ranges=None,
    r_lim: tuple[float, float] | None = None,
    color: str | None = None,
    label: str | None = None,
    marker: str = "o",
    ms: float = 3.8,
    lw: float = 1.7,
    ls="-",
    fill_alpha: float = 0.10,
    is_ref: bool = False,
    zorder: float = 4.0,
):
    """Plot a closed series polygon on a polar radar axes created by `radar_axes()`."""
    ang = np.asarray(angles, dtype=float)
    raw = np.asarray(values, dtype=float)
    if ang.shape != raw.shape:
        raise ValueError(f"angles shape {ang.shape} != values shape {raw.shape}")

    meta = getattr(ax, "_figkit_radar_meta", None)
    if ranges is None and meta is not None:
        bounds = meta["bounds"]
    elif ranges is None:
        bounds = [(0.0, 1.0)] * len(ang)
    elif len(ranges) == 2 and not isinstance(ranges[0], (list, tuple, np.ndarray)):
        bounds = [(float(ranges[0]), float(ranges[1]))] * len(ang)
    else:
        bounds = [(float(a), float(b)) for a, b in ranges]

    r_lo, r_hi = meta["r_lim"] if (r_lim is None and meta is not None) else (
        (0.15, 1.0) if r_lim is None else (float(r_lim[0]), float(r_lim[1]))
    )
    normed = np.empty_like(raw)
    for j, (val, (lo, hi)) in enumerate(zip(raw, bounds)):
        frac = 0.5 if hi <= lo else np.clip((val - lo) / (hi - lo), 0.0, 1.0)
        normed[j] = r_lo + (r_hi - r_lo) * frac

    ang_c = np.append(ang, ang[0])
    val_c = np.append(normed, normed[0])
    col = (style.NAVY if is_ref else style.BLUE) if color is None else color

    if is_ref:
        (line,) = ax.plot(ang_c, val_c, color=col, lw=min(lw, 1.3), ls=_REF_DASH, label=label, zorder=zorder)
        rmk = "D" if marker == "o" else marker
        ax.plot(ang, normed, **style.hollow_dot(col, marker=rmk, ms=ms, mew=1.0, zorder=zorder + 0.5))
        return line

    (line,) = ax.plot(ang_c, val_c, color=col, lw=lw, ls=ls, label=label, zorder=zorder)
    if fill_alpha > 0:
        ax.fill(ang_c, val_c, color=col, alpha=fill_alpha, zorder=zorder - 0.5)
    ax.plot(ang, normed, **style.dot(col, marker=marker, ms=ms, mew=0.65, zorder=zorder + 0.5))
    return line


def radar_axes(
    ax,
    labels,
    series: dict[str, list[float] | np.ndarray] | None = None,
    *,
    ranges=None,
    colors=None,
    linestyles=None,
    ref_keys=None,
    fill_alpha: float = 0.10,
    rings: int = 4,
    r_lim: tuple[float, float] = (0.15, 1.0),
    label_pad: float = 1.18,
    show_ring_labels: bool = False,
    show_spoke_ticks: bool = False,
):
    """Render a polygonal polar radar frame (and optional series dict) on `projection='polar'` axes."""
    n_axes = len(labels)
    if n_axes < 3:
        raise ValueError("Radar chart requires at least 3 axes")

    vals_map = {}
    if series is not None:
        if not series:
            raise ValueError("series must be non-empty when provided")
        vals_map = {k: np.asarray(v, dtype=float) for k, v in series.items()}
        for name, arr in vals_map.items():
            if len(arr) != n_axes:
                raise ValueError(f"Series {name!r} has length {len(arr)}, expected {n_axes}")

    if ranges is None:
        if vals_map:
            all_vals = np.vstack(list(vals_map.values()))
            lo_v = np.nanmin(all_vals, axis=0)
            hi_v = np.nanmax(all_vals, axis=0)
            span = np.where(hi_v > lo_v, hi_v - lo_v, 1.0)
            bounds = [(float(l - 0.15 * s), float(h + 0.1 * s)) for l, h, s in zip(lo_v, hi_v, span)]
        else:
            bounds = [(0.0, 1.0)] * n_axes
    elif len(ranges) == 2 and not isinstance(ranges[0], (list, tuple, np.ndarray)):
        bounds = [(float(ranges[0]), float(ranges[1]))] * n_axes
    else:
        if len(ranges) != n_axes:
            raise ValueError("Per-spoke ranges length must match labels length")
        bounds = [(float(a), float(b)) for a, b in ranges]

    r_lo, r_hi = float(r_lim[0]), float(r_lim[1])
    angles = np.linspace(0.0, 2.0 * np.pi, n_axes, endpoint=False)
    angles_closed = np.append(angles, angles[0])

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_facecolor("white")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.fill(angles_closed, np.full_like(angles_closed, r_hi), color=style.THEME["face"], zorder=0)
    ring_radii = np.linspace(r_lo, r_hi, rings)
    grid_col = style.THEME["grid"] if style.THEME.get("name") != "white" else style.LIGHT
    edge_col = style.THEME["edge"]
    for idx, rr in enumerate(ring_radii):
        is_outer = idx == len(ring_radii) - 1
        ax.plot(
            angles_closed,
            np.full_like(angles_closed, rr),
            color=edge_col if is_outer else grid_col,
            lw=0.85 if is_outer else 0.7,
            zorder=1,
        )
    for ang in angles:
        ax.plot([ang, ang], [r_lo, r_hi], color=grid_col, lw=0.7, zorder=1)

    ax._figkit_radar_angles = angles
    ax._figkit_radar_meta = dict(bounds=bounds, r_lim=(r_lo, r_hi))

    if vals_map:
        ref_set = set() if ref_keys is None else set(ref_keys)
        default_cols = [style.REDS[1], style.GRAY, style.BLUES[1], style.TEAL, style.PURPLE]
        default_ls = ["-", style.DASH, "-", style.DASH_S, style.DOT]
        names = list(vals_map.keys())
        if colors is None:
            col_list = [default_cols[i % len(default_cols)] for i in range(len(names))]
        elif isinstance(colors, dict):
            col_list = [colors[n] for n in names]
        else:
            col_list = list(colors)
        if linestyles is None:
            ls_list = [default_ls[i % len(default_ls)] for i in range(len(names))]
        elif isinstance(linestyles, dict):
            ls_list = [linestyles[n] for n in names]
        else:
            ls_list = list(linestyles)

        for idx, name in enumerate(names):
            radar_plot(
                ax, angles, vals_map[name],
                ranges=bounds, r_lim=(r_lo, r_hi),
                color=col_list[idx], label=name, ls=ls_list[idx],
                fill_alpha=fill_alpha, is_ref=(name in ref_set), zorder=3.0 + idx,
            )

    ax.set_ylim(0.0, r_hi * (label_pad + 0.16))
    ax.set_yticks([])
    ax.set_xticks([])

    for ang, lbl in zip(angles, labels):
        s, c = np.sin(ang), np.cos(ang)
        ha = "center" if abs(s) < 0.22 else ("left" if s > 0 else "right")
        va = "center" if abs(c) < 0.22 else ("bottom" if c > 0 else "top")
        r_txt = r_hi * (label_pad - 0.04 if abs(c) > 0.8 else label_pad + 0.04 * abs(s))
        ax.text(ang, r_txt, lbl, ha=ha, va=va, fontsize=7.5, color=style.INK, clip_on=False)

    halo_pe = style.halo(lw=1.8, color=style.THEME["face"])
    if show_spoke_ticks:
        for ang, (lo_j, hi_j) in zip(angles, bounds):
            for rr in ring_radii[1:]:
                vj = lo_j + (rr - r_lo) / (r_hi - r_lo) * (hi_j - lo_j)
                ax.text(
                    ang, rr, style.fmt_num(vj, nd=0),
                    ha="center", va="center", fontsize=6.4, color=style.INK2,
                    path_effects=halo_pe, zorder=6.5,
                )
    elif show_ring_labels:
        lo0, hi0 = bounds[0]
        for rr in ring_radii[1:]:
            val0 = lo0 + (rr - r_lo) / (r_hi - r_lo) * (hi0 - lo0)
            ax.text(
                0.08, rr, style.fmt_num(val0, nd=0),
                ha="left", va="center", fontsize=6.5, color=style.INK2,
                path_effects=halo_pe,
            )
    return ax


# ------------------------------------------------------ 12. pareto_frontier ----
def pareto_frontier(
    ax,
    x,
    y,
    labels,
    *,
    colors=None,
    markers=None,
    is_ref=None,
    maximize_x: bool = False,
    maximize_y: bool = True,
    log_x: bool = True,
    shade_dominated: bool = True,
    label_offsets: dict | None = None,
    fontsize: float = 7.0,
) -> dict:
    """Plot efficiency-accuracy Pareto frontier with dominated shading, halo labels & hollow ref."""
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    n = len(labels)
    if not (xs.shape == ys.shape == (n,)):
        raise ValueError("x, y, and labels must have equal length")

    refs = np.zeros(n, dtype=bool) if is_ref is None else np.asarray(is_ref, dtype=bool)
    cols = [style.BLUE if not refs[i] else style.NAVY for i in range(n)] if colors is None else list(colors)
    mks = ["o" if not refs[i] else "D" for i in range(n)] if markers is None else list(markers)

    core = [i for i in range(n) if not refs[i]]
    pareto_idx = []
    for i in core:
        dominated = False
        for j in core:
            if i == j:
                continue
            bx = (xs[j] >= xs[i]) if maximize_x else (xs[j] <= xs[i])
            by = (ys[j] >= ys[i]) if maximize_y else (ys[j] <= ys[i])
            strict = (xs[j] > xs[i] if maximize_x else xs[j] < xs[i]) or (
                ys[j] > ys[i] if maximize_y else ys[j] < ys[i]
            )
            if bx and by and strict:
                dominated = True
                break
        if not dominated:
            pareto_idx.append(i)
    pareto_idx.sort(key=lambda idx: xs[idx])

    if log_x:
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(mticker.NullLocator())

    fx = xs[pareto_idx]
    fy = ys[pareto_idx]
    if len(pareto_idx) >= 2:
        ax.plot(fx, fy, color=style.BLUE, lw=1.7, zorder=3)
        if shade_dominated:
            y_floor = float(ys.min()) - 0.15 * (float(ys.max() - ys.min()) or 1.0)
            ax.fill_between(fx, y_floor, fy, color=style.PALE_BLUE, alpha=0.36, lw=0, zorder=1)

    y_span = float(ys.max() - ys.min()) or 1.0
    halo_pe = style.halo(lw=2.0, color=style.THEME["face"])
    for i, lab in enumerate(labels):
        dot_fn = style.hollow_dot if refs[i] else style.dot
        ax.plot(xs[i], ys[i], **dot_fn(cols[i], marker=mks[i], ms=5.0 if i in pareto_idx else 4.6, zorder=5))
        if label_offsets and lab in label_offsets:
            xf, dy, ha, va = label_offsets[lab]
            tx = xs[i] * xf if log_x else xs[i] + xf
            ty = ys[i] + dy
        else:
            on_front = i in pareto_idx
            tx = xs[i] * (0.94 if on_front else 1.06) if log_x else xs[i]
            ty = ys[i] + (0.06 * y_span if on_front else -0.07 * y_span)
            ha = "right" if on_front else "left"
            va = "bottom" if on_front else "top"
        ink = style.BLUE_DEEP if cols[i] == style.BLUE else (
            style.ORANGE_DEEP if cols[i] in (style.ORANGE, style.RED) else style.INK
        )
        ax.text(tx, ty, str(lab), ha=ha, va=va, fontsize=fontsize,
                fontweight="bold" if cols[i] == style.BLUE else "normal",
                color=ink, path_effects=halo_pe, zorder=6)

    return dict(pareto_indices=pareto_idx, frontier_x=fx, frontier_y=fy)


# ------------------------------------------------------ 13. ablation_deltas ----
def ablation_deltas(
    ax,
    x_positions,
    values,
    baseline: float,
    *,
    yerr=None,
    color: str | None = None,
    nd: int = 1,
    fontsize: float = 6.8,
    arrow_lw: float = 0.9,
    min_drop: float = 1e-6,
    orient: str = "v",
):
    """Draw a dashed full-model baseline and signed drop/gain arrows (`orient='v'|'h'`)."""
    if orient not in ("v", "h"):
        raise ValueError(f"orient must be 'v' or 'h', got {orient!r}")
    pos = np.asarray(x_positions, dtype=float)
    ys = np.asarray(values, dtype=float)
    if len(pos) != len(ys):
        raise ValueError("x_positions and values must have equal length")
    errs = np.zeros_like(ys) if yerr is None else np.broadcast_to(np.asarray(yerr, dtype=float), ys.shape)

    ref_col = style.BLUES[2]
    artists = []
    if orient == "v":
        ax.axhline(baseline, color=ref_col, lw=0.95, ls=style.DASH_S, zorder=2)
        y0, y1 = ax.get_ylim()
        span = abs(y1 - y0) or 1.0
        pad = 0.018 * span
        err_gap = 0.012 * span
        for x, val, err in zip(pos, ys, errs):
            delta = float(val) - float(baseline)
            if abs(delta) < min_drop:
                continue
            col = (style.REDS[2] if delta < 0 else style.BLUES[2]) if color is None else color
            tip_y = float(val) + (float(err) + err_gap if delta < 0 else -(float(err) + err_gap))
            tip_y = min(tip_y, float(baseline) - 0.01 * span) if delta < 0 else max(tip_y, float(baseline) + 0.01 * span)
            arr = ax.annotate(
                "", xy=(x, tip_y), xytext=(x, baseline),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=arrow_lw, mutation_scale=7.5, shrinkA=1.0, shrinkB=1.0),
                zorder=5,
            )
            txt_y = max(float(val) + float(err), float(baseline)) + pad
            txt = ax.text(x, txt_y, style.fmt_num(delta, nd=nd, sign=True),
                          ha="center", va="bottom", fontsize=fontsize, color=col, zorder=6)
            artists.append((arr, txt))
    else:
        ax.axvline(baseline, color=ref_col, lw=0.95, ls=style.DASH_S, zorder=2)
        x0, x1 = ax.get_xlim()
        span = abs(x1 - x0) or 1.0
        pad = 0.02 * span
        err_gap = 0.012 * span
        for y, val, err in zip(pos, ys, errs):
            delta = float(val) - float(baseline)
            if abs(delta) < min_drop:
                continue
            col = (style.REDS[2] if delta < 0 else style.BLUES[2]) if color is None else color
            tip_x = float(val) + (float(err) + err_gap if delta < 0 else -(float(err) + err_gap))
            tip_x = min(tip_x, float(baseline) - 0.01 * span) if delta < 0 else max(tip_x, float(baseline) + 0.01 * span)
            arr = ax.annotate(
                "", xy=(tip_x, y), xytext=(baseline, y),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=arrow_lw, mutation_scale=7.5, shrinkA=1.0, shrinkB=1.0),
                zorder=5,
            )
            txt_x = max(float(val) + float(err), float(baseline)) + pad
            txt = ax.text(txt_x, y, style.fmt_num(delta, nd=nd, sign=True),
                          ha="left", va="center", fontsize=fontsize, color=col, zorder=6)
            artists.append((arr, txt))
    return artists


# ------------------------------------------------------ 14. stacked_composition ----
def stacked_composition(
    ax,
    categories,
    segments,
    *,
    segment_labels=None,
    colors=None,
    hatches=None,
    width: float = 0.52,
    normalize: bool = True,
    min_label_pct: float = 10.0,
    fontsize: float = 6.6,
    show_legend: bool = True,
) -> dict:
    """Draw print-safe hatched 100% stacked composition bars with WCAG-AA auto-ink labels."""
    arr = np.asarray(segments, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != len(categories):
        raise ValueError("segments must have shape (len(categories), n_segments)")
    n_cats, n_segs = arr.shape
    shares = arr.copy()
    if normalize:
        totals = shares.sum(axis=1, keepdims=True)
        shares = np.divide(shares, np.where(totals > 0, totals, 1.0)) * 100.0

    default_cols = [style.BLUES[2], style.GRAY, style.REDS[0], style.TEAL, style.GOLD]
    default_hatches = ["", "///", "...", "xxx", "\\\\\\"]
    cols = [default_cols[j % len(default_cols)] for j in range(n_segs)] if colors is None else list(colors)
    htch = [default_hatches[j % len(default_hatches)] for j in range(n_segs)] if hatches is None else list(hatches)
    s_labs = [f"Part {j + 1}" for j in range(n_segs)] if segment_labels is None else list(segment_labels)

    xr = np.arange(n_cats, dtype=float)
    bottom = np.zeros(n_cats, dtype=float)
    for j in range(n_segs):
        vals = shares[:, j]
        col = cols[j]
        h = htch[j]
        ax.bar(
            xr, vals, width=width, bottom=bottom, color=col,
            edgecolor=style.INK, linewidth=0.65, hatch=h, label=s_labs[j], zorder=3,
        )
        for xi, b, v in zip(xr, bottom, vals):
            if v >= min_label_pct:
                txt = style.fmt_num(v, 0) + "%"
                if h:
                    ax.text(
                        xi, b + 0.5 * v, txt, ha="center", va="center",
                        fontsize=fontsize, color=style.INK,
                        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92),
                        zorder=5,
                    )
                else:
                    ax.text(
                        xi, b + 0.5 * v, txt, ha="center", va="center",
                        fontsize=fontsize + 0.1, color=style.contrast_text(col), zorder=5,
                    )
        bottom = bottom + vals

    ax.set_xticks(xr)
    ax.set_xticklabels([str(c) for c in categories])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    if normalize:
        ax.set_ylim(0.0, 122.0 if show_legend else 104.0)
        ax.set_yticks([0, 25, 50, 75, 100])
    if show_legend:
        ax.legend(loc="upper center", ncol=min(n_segs, 3), fontsize=fontsize,
                  columnspacing=0.75, handlelength=1.35)
    return dict(shares=shares)


# ------------------------------------------------------ 15. roc_panel ----
def roc_panel(
    ax,
    curves,
    *,
    show_chance: bool = True,
    fill_ci: bool = True,
    show_legend: bool = True,
    legend_loc: str = "lower right",
    xlabel: str = "False positive rate",
    ylabel: str = "True positive rate",
    fontsize: float = 6.8,
) -> list[dict]:
    """Plot ROC curves with optional 95% CI bands, chance diagonal, AUC readouts & hollow ref."""
    if show_chance:
        ax.plot([0.0, 1.0], [0.0, 1.0], color=style.MID, lw=0.85, ls=style.DASH, zorder=1)

    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    summary = []
    for idx, spec in enumerate(curves):
        fpr = np.asarray(spec["fpr"], dtype=float)
        tpr = np.asarray(spec["tpr"], dtype=float)
        auc = float(spec["auc"]) if "auc" in spec else float(_trapz(tpr, fpr))
        is_ref = bool(spec.get("is_ref", False))
        col = spec.get("color", style.NAVY if is_ref else style.CYCLE[idx % len(style.CYCLE)])
        name = str(spec["label"])
        full_lab = f"{name} ({style.fmt_num(auc, 3)})"

        if fill_ci and "tpr_lo" in spec and "tpr_hi" in spec and not is_ref:
            ax.fill_between(
                fpr,
                np.asarray(spec["tpr_lo"], dtype=float),
                np.asarray(spec["tpr_hi"], dtype=float),
                color=col, alpha=0.16, lw=0, zorder=2,
            )
        if is_ref:
            ax.plot(fpr, tpr, color=col, lw=float(spec.get("lw", 1.25)), ls=_REF_DASH, label=full_lab, zorder=3.5)
            mid_i = len(fpr) // 3
            ax.plot(fpr[mid_i], tpr[mid_i], **style.hollow_dot(col, marker="D", ms=4.2, mew=0.95, zorder=4.5))
        else:
            ax.plot(fpr, tpr, color=col, lw=float(spec.get("lw", 1.75)), ls="-", label=full_lab, zorder=4)
        summary.append(dict(label=name, auc=auc))

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", ".25", ".50", ".75", "1"])
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", ".25", ".50", ".75", "1"])
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if show_legend:
        ax.legend(loc=legend_loc, fontsize=fontsize, handlelength=1.5)
    return summary


# ------------------------------------------------------ 16. calibration_panel ----
def calibration_panel(
    ax,
    bins_conf,
    curves,
    *,
    show_diagonal: bool = True,
    shade_gap_idx: int | None = 0,
    show_legend: bool = True,
    legend_loc: str = "upper left",
    xlabel: str = "Predicted confidence",
    ylabel: str = "Observed accuracy",
    fontsize: float = 6.8,
) -> list[dict]:
    """Plot a reliability / calibration diagram with ECE gap shading and diagonal reference."""
    conf = np.asarray(bins_conf, dtype=float)
    if show_diagonal:
        ax.plot([0.0, 1.0], [0.0, 1.0], color=style.MID, lw=0.85, ls=style.DASH, zorder=1)

    markers = ("o", "^", "s", "D")
    summary = []
    for idx, spec in enumerate(curves):
        acc = np.asarray(spec["acc"], dtype=float)
        if acc.shape != conf.shape:
            raise ValueError(f"Curve {spec.get('label')!r} shape {acc.shape} != bins_conf shape {conf.shape}")
        is_ref = bool(spec.get("is_ref", False))
        col = spec.get("color", style.NAVY if is_ref else style.CYCLE[idx % len(style.CYCLE)])
        mk = spec.get("marker", "D" if is_ref else markers[idx % len(markers)])
        name = str(spec["label"])

        if "ece" in spec:
            ece = float(spec["ece"])
        elif "weights" in spec:
            w = np.asarray(spec["weights"], dtype=float)
            w = w / w.sum()
            ece = float(np.sum(w * np.abs(acc - conf)))
        else:
            ece = float(np.mean(np.abs(acc - conf)))

        if shade_gap_idx is not None and idx == shade_gap_idx:
            ax.fill_between(conf, acc, conf, color=col, alpha=0.14, lw=0, zorder=1.5)

        if is_ref:
            ax.plot(conf, acc, color=col, lw=1.2, ls=_REF_DASH, zorder=3)
            ax.plot(conf, acc, **style.hollow_dot(col, marker=mk, ms=4.2, mew=0.95, label=name, zorder=4))
        else:
            ax.plot(conf, acc, color=col, lw=1.7, zorder=3.5)
            ax.plot(conf, acc, **style.dot(col, marker=mk, ms=4.3, mew=0.65, label=name, zorder=4.5))
        summary.append(dict(label=name, ece=ece))

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.03)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", ".25", ".50", ".75", "1"])
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", ".25", ".50", ".75", "1"])
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if show_legend:
        ax.legend(loc=legend_loc, fontsize=fontsize, handlelength=1.4)
    return summary


# ------------------------------------------------------ 17. confusion_matrix ----
def confusion_matrix(
    ax,
    matrix,
    x_labels,
    y_labels,
    *,
    cmap=None,
    normalize: bool = False,
    fmt: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    fontsize: float = 7.2,
    xlabel: str | None = "Predicted",
    ylabel: str | None = "True",
    grid_lw: float = 1.0,
    show_colorbar: bool = False,
    show_margins: bool = False,
):
    """Draw a 100% pure-vector `pcolormesh` confusion/count matrix with WCAG-AA ink & optional `(n=...)` margins."""
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
    nrows, ncols = arr.shape
    if len(y_labels) != nrows or len(x_labels) != ncols:
        raise ValueError("x_labels/y_labels must match matrix columns/rows")

    row_sums = arr.sum(axis=1)
    col_sums = arr.sum(axis=0)
    vals = arr.copy()
    if normalize:
        vals = np.divide(vals, np.where(row_sums[:, None] == 0, 1.0, row_sums[:, None])) * 100.0

    cm = style.tint_cmap() if cmap is None else (style.tint_cmap(cmap) if isinstance(cmap, str) else cmap)
    lo = float(vals.min()) if vmin is None else float(vmin)
    hi = float(vals.max()) if vmax is None else float(vmax)
    if hi <= lo:
        hi = lo + 1.0
    norm = Normalize(vmin=lo, vmax=hi)

    style.no_grid(ax, facecolor="white")
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_edgecolor(style.THEME["edge"])
        ax.spines[sp].set_linewidth(0.7)

    mesh = ax.pcolormesh(
        np.arange(ncols + 1),
        np.arange(nrows + 1),
        vals,
        cmap=cm,
        norm=norm,
        edgecolors="white",
        linewidth=grid_lw,
        shading="flat",
        zorder=1,
    )
    ax.set_xlim(0, ncols)
    ax.set_ylim(nrows, 0)
    ax.set_xticks(np.arange(ncols) + 0.5)
    ax.set_yticks(np.arange(nrows) + 0.5)
    if show_margins:
        xlabs = [f"{v}\n(n={style.fmt_num(s, 0)})" for v, s in zip(x_labels, col_sums)]
        ylabs = [f"{v} (n={style.fmt_num(s, 0)})" for v, s in zip(y_labels, row_sums)]
    else:
        xlabs = [str(v) for v in x_labels]
        ylabs = [str(v) for v in y_labels]
    ax.set_xticklabels(xlabs)
    ax.set_yticklabels(ylabs)
    ax.tick_params(axis="both", length=0, pad=2.5)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    use_fmt = "{:.0f}" if fmt is None else fmt
    for i in range(nrows):
        for j in range(ncols):
            v = float(vals[i, j])
            cell_rgba = cm(norm(v))
            fg = style.contrast_text(cell_rgba, base="white")
            if use_fmt == "{:.0f}":
                txt = style.fmt_num(v, nd=0)
            elif use_fmt == "{:.1f}":
                txt = style.fmt_num(v, nd=1)
            else:
                txt = use_fmt.format(style.r_half(v, 1)).replace("-", "\u2212")
            ax.text(
                j + 0.5, i + 0.5, txt,
                ha="center", va="center", fontsize=fontsize,
                fontweight="bold" if i == j else "normal",
                color=fg, zorder=3,
            )

    if show_colorbar:
        cax = ax.inset_axes([1.04, 0.0, 0.055, 1.0])
        cb = ax.figure.colorbar(mesh, cax=cax)
        cb.solids.set_rasterized(False)
        cb.outline.set_linewidth(0.6)
        cb.ax.tick_params(labelsize=6.8)
    return mesh


# ------------------------------------------------------ 18. legend_panel & hatch handles ----
def legend_panel(
    ax,
    handles,
    labels,
    *,
    title: str | None = None,
    loc: str = "center",
    fontsize: float = 7.5,
    ncol: int = 1,
    **kw,
):
    """Turn `ax` into a clean dedicated legend panel."""
    ax.set_axis_off()
    leg_kw = dict(loc=loc, fontsize=fontsize, ncol=ncol, title=title)
    leg_kw.update(kw)
    return ax.legend(handles, labels, **leg_kw)


def hatch_legend_handles(entries, *, facecolor=None, edgecolor=None) -> list[Patch]:
    """Create crisp Patch handles for orthogonal hatch legends (`entries=[(label, hatch), ...]`)."""
    fc = "white" if facecolor is None else facecolor
    ec = style.INK if edgecolor is None else edgecolor
    return [Patch(facecolor=fc, edgecolor=ec, hatch=str(h), lw=0.75, label=str(lbl)) for lbl, h in entries]


# ===================================================== Phase 4 v0.4 Primitives
# ------------------------------------------------------ 19. benchmark_heatmap ----
def benchmark_heatmap(
    ax,
    values,
    row_labels,
    col_labels,
    *,
    higher_better=None,
    hero_rows=None,
    summary_row=None,
    summary_label: str = "% Gain",
    fmt: str = "{:.1f}",
    col_margins=None,
    row_margins=None,
    fontsize: float = 7.0,
    cmap=None,
) -> dict:
    """Column-normalized dual-polarity pure-vector benchmark heatmap table with optional hero & summary rows."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D values array, got shape {arr.shape}")
    nrows, ncols = arr.shape
    if len(row_labels) != nrows or len(col_labels) != ncols:
        raise ValueError("row_labels/col_labels must match values shape")

    hb = [True] * ncols if higher_better is None else [bool(v) for v in higher_better]
    if len(hb) != ncols:
        raise ValueError("higher_better length must match ncols")
    heroes = set() if hero_rows is None else set(hero_rows)

    cm_hi = style.tint_cmap("blue") if cmap is None else (style.tint_cmap(cmap) if isinstance(cmap, str) else cmap)
    cm_lo = LinearSegmentedColormap.from_list("bench_lo", [style.REDS[1], style.THEME["legend_face"]])

    style.no_grid(ax, facecolor="white")
    total_rows = nrows + (1 if summary_row is not None else 0)
    col_mins, col_maxs = [], []

    for j in range(ncols):
        col_v = arr[:, j]
        finite = col_v[np.isfinite(col_v)]
        lo = float(finite.min()) if finite.size else 0.0
        hi = float(finite.max()) if finite.size else 1.0
        if hi <= lo:
            hi = lo + 1.0
        col_mins.append(lo)
        col_maxs.append(hi)
        norm = Normalize(vmin=lo, vmax=hi)
        cm = cm_hi if hb[j] else cm_lo

        masked = np.ma.masked_invalid(col_v.reshape(nrows, 1))
        cm_copy = cm.copy()
        cm_copy.set_bad(style.THEME["legend_face"])
        ax.pcolormesh(
            [j, j + 1], np.arange(nrows + 1), masked,
            cmap=cm_copy, norm=norm, edgecolors="white", linewidth=1.1, shading="flat", zorder=1,
        )

        for i in range(nrows):
            v = float(col_v[i])
            if not np.isfinite(v):
                ax.text(j + 0.5, i + 0.5, "\u2014", ha="center", va="center",
                        fontsize=fontsize, color=style.INK2, zorder=3)
                continue
            cell_rgba = cm(norm(v))
            fg = style.contrast_text(cell_rgba, base="white")
            txt = style.fmt_num(v, nd=1) if fmt == "{:.1f}" else (
                style.fmt_num(v, nd=0) if fmt == "{:.0f}" else fmt.format(style.r_half(v, 2)).replace("-", "\u2212")
            )
            ax.text(
                j + 0.5, i + 0.5, txt, ha="center", va="center",
                fontsize=fontsize, fontweight="bold" if i in heroes else "normal",
                color=fg, zorder=3,
            )

    for hi_r in heroes:
        if 0 <= hi_r < nrows:
            ax.add_patch(Rectangle((0.02, hi_r + 0.02), ncols - 0.04, 0.96,
                                   fc="none", ec=style.NAVY, lw=1.25, zorder=4))

    if summary_row is not None:
        s_arr = np.asarray(summary_row, dtype=float)
        if len(s_arr) != ncols:
            raise ValueError("summary_row length must match ncols")
        ax.add_patch(Rectangle((0, nrows), ncols, 1.0, fc="white", ec="none", zorder=1.5))
        ax.axhline(nrows, color=style.INK, lw=0.95, zorder=4)
        pos_ink = style.GREEN if style.wcag_contrast_ratio(style.GREEN, "white") >= 4.5 else style.TEAL_DEEP
        neg_ink = style.RED_ALERT if style.wcag_contrast_ratio(style.RED_ALERT, "white") >= 4.5 else style.REDS[2]
        for j, sv in enumerate(s_arr):
            if not np.isfinite(sv):
                continue
            col = pos_ink if sv >= 0 else neg_ink
            txt = style.fmt_num(sv, nd=1, sign=True) + "%"
            ax.text(j + 0.5, nrows + 0.5, txt, ha="center", va="center",
                    fontsize=fontsize, fontweight="bold", color=col, zorder=3)

    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_edgecolor(style.THEME["edge"])
        ax.spines[sp].set_linewidth(0.75)

    ax.set_xlim(0, ncols)
    ax.set_ylim(total_rows, 0)
    ax.set_xticks(np.arange(ncols) + 0.5)
    xlabs = [str(c) for c in col_labels]
    if col_margins is not None:
        xlabs = [f"{c}\n(n={style.fmt_num(m, 0)})" for c, m in zip(xlabs, col_margins)]
    ax.set_xticklabels(xlabs, fontsize=fontsize + 0.2)

    ylabs = [str(r) for r in row_labels]
    if row_margins is not None:
        ylabs = [f"{r} (n={style.fmt_num(m, 0)})" for r, m in zip(ylabs, row_margins)]
    if summary_row is not None:
        ylabs.append(str(summary_label))
    ax.set_yticks(np.arange(total_rows) + 0.5)
    ax.set_yticklabels(ylabs, fontsize=fontsize + 0.2)
    for hi_r in heroes:
        if 0 <= hi_r < nrows:
            ax.get_yticklabels()[hi_r].set_fontweight("bold")
            ax.get_yticklabels()[hi_r].set_color(style.NAVY)
    if summary_row is not None:
        ax.get_yticklabels()[-1].set_fontstyle("italic")
        ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="both", length=0, pad=3.0)
    return dict(nrows=nrows, ncols=ncols, col_mins=col_mins, col_maxs=col_maxs)


# ------------------------------------------------------ 20. dot_matrix ----
def dot_matrix(
    ax,
    sizes,
    colors_val,
    row_labels,
    col_labels,
    *,
    cmap=None,
    size_range: tuple[float, float] = (18.0, 220.0),
    size_label: str = "Frequency (%)",
    color_label: str = "Effect",
    vmin: float | None = None,
    vmax: float | None = None,
    show_colorbar: bool = True,
    show_size_legend: bool = True,
) -> dict:
    """Draw a 2D bubble/dot matrix encoding frequency/significance in circle area and effect in fill color."""
    s_arr = np.asarray(sizes, dtype=float)
    c_arr = np.asarray(colors_val, dtype=float)
    if s_arr.ndim != 2 or s_arr.shape != c_arr.shape:
        raise ValueError("sizes and colors_val must be 2D arrays of identical shape")
    nrows, ncols = s_arr.shape
    if len(row_labels) != nrows or len(col_labels) != ncols:
        raise ValueError("row_labels/col_labels must match matrix dimensions")

    valid_s = s_arr[np.isfinite(s_arr) & (s_arr > 0)]
    s_min = float(valid_s.min()) if valid_s.size else 0.0
    s_max = float(valid_s.max()) if valid_s.size else 1.0
    valid_c = c_arr[np.isfinite(c_arr)]
    c_min = float(valid_c.min()) if vmin is None else float(vmin)
    c_max = float(valid_c.max()) if vmax is None else float(vmax)
    if c_max <= c_min:
        c_max = c_min + 1.0

    is_signed = c_min < 0.0 < c_max
    if cmap is None:
        cm = style.diverging_cmap() if is_signed else style.tint_cmap("blue")
    else:
        cm = style.tint_cmap(cmap) if isinstance(cmap, str) else cmap
    if is_signed:
        lim = max(abs(c_min), abs(c_max))
        norm = TwoSlopeNorm(0.0, -lim, lim)
    else:
        norm = Normalize(vmin=c_min, vmax=c_max)

    xs, ys, ss, cs = [], [], [], []
    s_lo, s_hi = float(size_range[0]), float(size_range[1])
    for i in range(nrows):
        for j in range(ncols):
            sv, cv = float(s_arr[i, j]), float(c_arr[i, j])
            if not (np.isfinite(sv) and sv > 0 and np.isfinite(cv)):
                continue
            frac = 1.0 if s_max <= s_min else (sv - s_min) / (s_max - s_min)
            xs.append(j)
            ys.append(i)
            ss.append(s_lo + frac * (s_hi - s_lo))
            cs.append(cv)

    sc = ax.scatter(xs, ys, s=ss, c=cs, cmap=cm, norm=norm, edgecolors=style.INK, linewidths=0.6, zorder=3)
    ax.set_xlim(-0.6, ncols - 0.4)
    ax.set_ylim(nrows - 0.4, -0.6)
    ax.set_xticks(range(ncols))
    ax.set_xticklabels([str(c) for c in col_labels])
    ax.set_yticks(range(nrows))
    ax.set_yticklabels([str(r) for r in row_labels])
    ax.tick_params(axis="both", length=0, pad=3.5)

    if show_colorbar:
        cax = ax.inset_axes([1.03, 0.06, 0.045, 0.88])
        cb = ax.figure.colorbar(sc, cax=cax)
        cb.solids.set_rasterized(False)
        cb.outline.set_linewidth(0.6)
        cb.ax.tick_params(labelsize=6.8)
        if color_label:
            cb.set_label(color_label, fontsize=7.2)

    if show_size_legend and valid_s.size:
        ref_vals = [s_min, 0.5 * (s_min + s_max), s_max] if s_max > s_min else [s_max]
        handles = []
        for rv in ref_vals:
            frac = 1.0 if s_max <= s_min else (rv - s_min) / (s_max - s_min)
            ms = float(np.sqrt(s_lo + frac * (s_hi - s_lo)))
            handles.append(Line2D(
                [], [], marker="o", ls="none", ms=ms, mfc=style.THEME["dark"],
                mec=style.INK, mew=0.6, label=style.fmt_num(rv, 0),
            ))
        ax.legend(
            handles=handles, title=size_label, loc="lower center",
            bbox_to_anchor=(0.5, 1.02), ncol=len(handles),
            fontsize=6.6, title_fontsize=6.8, handletextpad=0.35, columnspacing=0.9,
        )

    return dict(size_min=s_min, size_max=s_max, color_min=c_min, color_max=c_max, scatter=sc)


# ------------------------------------------------------ 21. volcano_plot ----
def volcano_plot(
    ax,
    x,
    y_p,
    *,
    labels=None,
    x_thresh: float = 1.0,
    p_thresh: float = 0.05,
    top_k: int = 6,
    is_neg_log10: bool = False,
    up_color: str | None = None,
    down_color: str | None = None,
    ns_color: str | None = None,
    xlabel: str = r"$\log_2$ fold change",
    ylabel: str = r"$-\log_{10}(p)$",
    fontsize: float = 6.8,
) -> dict:
    """Draw a volcano plot with threshold lines, muted non-sig cloud, up/down hits & repelled top-k labels."""
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y_p, dtype=float) if is_neg_log10 else -np.log10(np.clip(np.asarray(y_p, dtype=float), 1e-300, 1.0))
    if xv.shape != yv.shape:
        raise ValueError("x and y_p must have matching shapes")

    y_cut = float(-np.log10(p_thresh))
    up = (xv >= x_thresh) & (yv >= y_cut)
    down = (xv <= -x_thresh) & (yv >= y_cut)
    ns = ~(up | down)

    c_up = style.RED if up_color is None else up_color
    c_dn = style.BLUE if down_color is None else down_color
    c_ns = style.LIGHT if ns_color is None else ns_color

    ax.axvline(-x_thresh, color=style.INK2, lw=0.8, ls=style.DASH_S, zorder=1)
    ax.axvline(x_thresh, color=style.INK2, lw=0.8, ls=style.DASH_S, zorder=1)
    ax.axhline(y_cut, color=style.INK2, lw=0.8, ls=style.DASH_S, zorder=1)

    ax.scatter(xv[ns], yv[ns], s=14, color=c_ns, alpha=0.65, edgecolors="none", zorder=2, label="n.s.")
    ax.scatter(xv[down], yv[down], s=22, color=c_dn, alpha=0.88, edgecolors="white", linewidths=0.4, zorder=3, label="Down")
    ax.scatter(xv[up], yv[up], s=22, color=c_up, alpha=0.88, edgecolors="white", linewidths=0.4, zorder=3, label="Up")

    if labels is not None and top_k > 0:
        sig_idx = np.flatnonzero(up | down)
        if sig_idx.size:
            score = np.abs(xv[sig_idx]) * yv[sig_idx]
            chosen = sig_idx[np.argsort(score)[::-1][:int(top_k)]]
            x_span = float(xv.max() - xv.min()) or 1.0
            y_span = float(yv.max() - yv.min()) or 1.0
            y_hi = float(yv.max()) + 0.16 * y_span
            ax.set_ylim(max(-0.15, float(yv.min()) - 0.05 * y_span), y_hi)
            ax.set_xlim(float(xv.min()) - 0.18 * x_span, float(xv.max()) + 0.18 * x_span)
            halo_pe = style.halo(lw=2.0, color=style.THEME["face"])

            for side_mask, side_sign, ink in (
                (xv[chosen] >= 0, 1.0, style.REDS[2]),
                (xv[chosen] < 0, -1.0, style.BLUES[2]),
            ):
                side_idx = chosen[side_mask]
                if not side_idx.size:
                    continue
                ty = style.repel(yv[side_idx], min_gap=0.11 * y_span, bounds=(y_cut + 0.04 * y_span, y_hi - 0.05 * y_span))
                for idx_pt, lab_y in zip(side_idx, ty):
                    tx = float(xv[idx_pt]) + side_sign * 0.07 * x_span
                    ax.plot([xv[idx_pt], tx], [yv[idx_pt], lab_y], color=style.INK2, lw=0.55, zorder=4)
                    ax.text(
                        tx, lab_y, str(labels[idx_pt]),
                        ha="left" if side_sign > 0 else "right", va="center",
                        fontsize=fontsize, fontweight="bold", color=ink,
                        path_effects=halo_pe, zorder=6,
                    )

    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return dict(n_up=int(up.sum()), n_down=int(down.sum()), n_ns=int(ns.sum()), y_thresh=y_cut)


# ------------------------------------------------------ 22. diverging_bars ----
def diverging_bars(
    ax,
    labels,
    values,
    *,
    errors=None,
    orient: str = "h",
    pos_color: str | None = None,
    neg_color: str | None = None,
    fmt_nd: int = 1,
    show_values: bool = True,
    ref: float = 0.0,
    fontsize: float = 7.0,
) -> dict:
    """Draw signed diverging bars extending +/- from `ref` with exact signed outside-tip labels."""
    if orient not in ("h", "v"):
        raise ValueError(f"orient must be 'h' or 'v', got {orient!r}")
    vals = np.asarray(values, dtype=float)
    n = len(labels)
    if vals.shape != (n,):
        raise ValueError("labels and values must have equal length")
    errs = np.zeros(n, dtype=float) if errors is None else np.asarray(errors, dtype=float)
    pc = style.BLUE if pos_color is None else pos_color
    nc = style.RED if neg_color is None else neg_color

    deltas = vals - float(ref)
    cols = [pc if d >= 0 else nc for d in deltas]
    idx = np.arange(n, dtype=float)
    max_ext = float(np.max(np.abs(deltas) + errs)) or 1.0
    pad = 0.04 * max_ext

    if orient == "h":
        ax.axvline(ref, color=style.INK, lw=0.9, zorder=3)
        ax.barh(idx, deltas, left=ref, height=0.62, color=cols, edgecolor=style.INK, linewidth=0.6,
                xerr=errs if errors is not None else None,
                error_kw=dict(ecolor=style.INK, elinewidth=0.8, capsize=0), zorder=2)
        ax.set_yticks(idx)
        ax.set_yticklabels([str(l) for l in labels])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        lo_lim = min(ref, float((vals - errs).min())) - 0.24 * max_ext
        hi_lim = max(ref, float((vals + errs).max())) + 0.24 * max_ext
        ax.set_xlim(lo_lim, hi_lim)
        if show_values:
            for yi, v, d, e in zip(idx, vals, deltas, errs):
                tx = (v + e + pad) if d >= 0 else (v - e - pad)
                ax.text(tx, yi, style.fmt_num(d, nd=fmt_nd, sign=True),
                        ha="left" if d >= 0 else "right", va="center",
                        fontsize=fontsize, color=style.BLUES[2] if d >= 0 else style.REDS[2], zorder=5)
    else:
        ax.axhline(ref, color=style.INK, lw=0.9, zorder=3)
        ax.bar(idx, deltas, bottom=ref, width=0.58, color=cols, edgecolor=style.INK, linewidth=0.6,
               yerr=errs if errors is not None else None,
               error_kw=dict(ecolor=style.INK, elinewidth=0.8, capsize=0), zorder=2)
        ax.set_xticks(idx)
        ax.set_xticklabels([str(l) for l in labels])
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
        lo_lim = min(ref, float((vals - errs).min())) - 0.22 * max_ext
        hi_lim = max(ref, float((vals + errs).max())) + 0.22 * max_ext
        ax.set_ylim(lo_lim, hi_lim)
        if show_values:
            for xi, v, d, e in zip(idx, vals, deltas, errs):
                ty = (v + e + pad) if d >= 0 else (v - e - pad)
                ax.text(xi, ty, style.fmt_num(d, nd=fmt_nd, sign=True),
                        ha="center", va="bottom" if d >= 0 else "top",
                        fontsize=fontsize, color=style.BLUES[2] if d >= 0 else style.REDS[2], zorder=5)

    return dict(n_pos=int((deltas >= 0).sum()), n_neg=int((deltas < 0).sum()), max_abs=max_ext)


# ------------------------------------------------------ 23. ridgeline ----
def ridgeline(
    ax,
    groups,
    labels,
    *,
    colors=None,
    overlap: float = 0.55,
    show_medians: bool = True,
    fill_alpha: float = 0.55,
    lw: float = 1.0,
    x_range: tuple[float, float] | None = None,
) -> dict:
    """Draw stacked overlapping pure-NumPy KDE ridgeline densities across ordered groups."""
    arrays = [np.asarray(g, dtype=float) for g in groups]
    k = len(arrays)
    if k == 0 or len(labels) != k:
        raise ValueError("groups and labels must be non-empty and have equal length")

    all_v = np.concatenate([a[np.isfinite(a)] for a in arrays])
    if x_range is None:
        pad = 0.12 * (float(all_v.max() - all_v.min()) or 1.0)
        x_lo, x_hi = float(all_v.min()) - pad, float(all_v.max()) + pad
    else:
        x_lo, x_hi = float(x_range[0]), float(x_range[1])
    grid = np.linspace(x_lo, x_hi, 180)

    if colors is None:
        cm = style.tint_cmap("blue")
        cols = [cm(0.28 + 0.65 * (i / max(k - 1, 1))) for i in range(k)]
    else:
        cols = list(colors)

    peak_h = 1.0 + float(np.clip(overlap, 0.0, 1.2))
    medians, means = [], []
    # Draw from top (k-1) to bottom (0) with rising zorder so front ridges cleanly occlude back ones
    for idx in range(k - 1, -1, -1):
        vals = arrays[idx][np.isfinite(arrays[idx])]
        dens = _gaussian_kde_1d(vals, grid)
        dmax = float(dens.max()) or 1.0
        y_base = float(idx)
        y_top = y_base + (dens / dmax) * peak_h
        z = 2.0 + (k - idx) * 2.0
        col = cols[idx]

        ax.fill_between(grid, y_base, y_top, facecolor=style.THEME["face"], edgecolor="none", zorder=z)
        ax.fill_between(grid, y_base, y_top, facecolor=col, edgecolor="none", alpha=fill_alpha, zorder=z + 0.3)
        ax.plot(grid, y_top, color=style.INK, lw=lw, zorder=z + 0.6)
        ax.plot([x_lo, x_hi], [y_base, y_base], color=style.THEME["edge"], lw=0.55, zorder=z + 0.4)

        med = float(np.median(vals))
        medians.append(style.r_half(med, 3))
        means.append(style.r_half(float(np.mean(vals)), 3))
        if show_medians:
            med_h = float(np.interp(med, grid, y_top))
            ax.plot([med, med], [y_base, med_h], color=style.INK, lw=1.1, ls=style.DASH_S, zorder=z + 0.8)

    medians.reverse()
    means.reverse()
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(-0.15, k - 1 + peak_h + 0.20)
    ax.set_yticks(range(k))
    ax.set_yticklabels([str(l) for l in labels])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    return dict(medians=medians, means=means)


# ------------------------------------------------------ 24. stacked_area ----
def stacked_area(
    ax,
    x,
    series,
    labels,
    *,
    colors=None,
    hatches=None,
    normalize: bool = False,
    baseline: str = "zero",
    events=None,
    direct_labels: bool = False,
    alpha: float = 0.88,
    fontsize: float = 6.8,
) -> dict:
    """Draw cumulative, 100% share, or symmetric stream stacked area with optional hatches & event callouts."""
    if baseline not in ("zero", "sym"):
        raise ValueError(f"baseline must be 'zero' or 'sym', got {baseline!r}")
    xs = np.asarray(x, dtype=float)
    arr = np.asarray(series, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != len(xs) or arr.shape[0] != len(labels):
        raise ValueError("series must have shape (len(labels), len(x))")

    n_s = arr.shape[0]
    totals = arr.sum(axis=0)
    vals = np.divide(arr, np.where(totals > 0, totals, 1.0)) * 100.0 if normalize else arr.copy()
    cols = [style.CYCLE[i % len(style.CYCLE)] for i in range(n_s)] if colors is None else list(colors)
    htch = [""] * n_s if hatches is None else list(hatches)

    cum = np.vstack([np.zeros_like(xs), np.cumsum(vals, axis=0)])
    if baseline == "sym":
        cum = cum - 0.5 * cum[-1]

    for i in range(n_s):
        y0, y1 = cum[i], cum[i + 1]
        col = cols[i]
        h = htch[i]
        ax.fill_between(xs, y0, y1, facecolor=col, edgecolor="none", alpha=alpha,
                        label=str(labels[i]), zorder=2)
        if h:
            ax.fill_between(xs, y0, y1, facecolor="none", edgecolor=style.INK,
                            hatch=h, linewidth=0.0, alpha=0.55, zorder=2.3)
        ax.plot(xs, y1, color=style.INK, lw=0.75, zorder=2.6)

        if direct_labels:
            thick = y1 - y0
            if len(xs) >= 5:
                margin = max(1, int(0.15 * len(xs)))
                bi = margin + int(np.argmax(thick[margin:len(xs) - margin]))
            else:
                bi = len(xs) // 2
            if thick[bi] > 0.08 * float(cum[-1].max() - cum[0].min()):
                ym = 0.5 * (y0[bi] + y1[bi])
                eff_bg = (*to_rgba(col)[:3], float(alpha))
                tc = style.contrast_text(eff_bg, base=style.THEME["face"])
                need_pill = bool(h) or style.wcag_contrast_ratio(tc, eff_bg, base=style.THEME["face"]) < 4.6
                if need_pill:
                    ax.text(xs[bi], ym, str(labels[i]), ha="center", va="center",
                            fontsize=fontsize, fontweight="bold", color=style.INK,
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92), zorder=5)
                else:
                    ax.text(xs[bi], ym, str(labels[i]), ha="center", va="center",
                            fontsize=fontsize, fontweight="bold", color=tc, zorder=5)

    y_min = float(cum[0].min())
    y_max = float(cum[-1].max())
    span = max(y_max - y_min, 1.0)
    if events:
        max_tier = max((int(ev[2]) if len(ev) > 2 else 0) for ev in events)
        ax.set_ylim(y_min, y_max + (0.24 + 0.12 * max_tier) * span)
        for ev in events:
            ex = float(ev[0])
            elab = str(ev[1])
            tier = int(ev[2]) if len(ev) > 2 else 0
            y_curve = float(np.interp(ex, xs, cum[-1]))
            y_lbl = y_max + (0.09 + 0.11 * tier) * span
            ax.annotate(
                elab, xy=(ex, y_curve), xytext=(ex, y_lbl),
                ha="center", va="bottom", fontsize=fontsize - 0.2, color=style.INK,
                bbox=style.bb(),
                arrowprops=dict(arrowstyle="-|>", color=style.INK2, lw=0.75, mutation_scale=7.0),
                zorder=6,
            )
    else:
        ax.set_ylim(y_min, y_max * (1.06 if not normalize else 1.02))

    ax.set_xlim(float(xs.min()), float(xs.max()))
    return dict(totals=totals, shares=vals)


# ------------------------------------------------------ 25. dual_y_curves ----
def dual_y_curves(
    ax,
    x,
    y_left,
    y_right,
    *,
    left_label: str = "Metric A",
    right_label: str = "Metric B",
    left_color: str | None = None,
    right_color: str | None = None,
    left_marker: str = "o",
    right_marker: str = "s",
    ref_band: tuple[float, float] | None = None,
    merge_legend: bool = True,
    legend_loc: str = "upper center",
    top_readouts=None,
) -> dict:
    """Draw a WCAG-safe color-locked dual-Y trade-off curve on `ax` and `ax.twinx()`."""
    xs = np.asarray(x, dtype=float)
    yl = np.asarray(y_left, dtype=float)
    yr = np.asarray(y_right, dtype=float)
    if not (xs.shape == yl.shape == yr.shape):
        raise ValueError("x, y_left, and y_right must have matching shapes")

    lc = style.BLUES[2] if left_color is None else left_color
    rc = style.REDS[2] if right_color is None else right_color

    if ref_band is not None:
        style.add_ref_band(ax, ref_band[0], ref_band[1], orientation="h")

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(style.THEME["spines_top_right"])
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)

    ax.spines["left"].set_edgecolor(lc)
    ax.tick_params(axis="y", colors=lc)
    ax.set_ylabel(left_label, color=lc)

    ax2.spines["right"].set_edgecolor(rc)
    ax2.tick_params(axis="y", colors=rc)
    ax2.set_ylabel(right_label, color=rc)

    (l1,) = ax.plot(xs, yl, color=lc, lw=1.8, ls="-", label=left_label, zorder=4)
    ax.plot(xs, yl, **style.dot(lc, marker=left_marker, ms=4.5, mew=0.7, zorder=4.5))
    (l2,) = ax2.plot(xs, yr, color=rc, lw=1.7, ls=style.DASH_S, label=right_label, zorder=4)
    ax2.plot(xs, yr, **style.dot(rc, marker=right_marker, ms=4.3, mew=0.7, zorder=4.5))

    if top_readouts is not None:
        y0, y1 = ax.get_ylim()
        span = y1 - y0
        ax.set_ylim(y0, y1 + 0.16 * span)
        for xi, txt in zip(xs, top_readouts):
            ax.text(xi, y1 + 0.04 * span, str(txt), ha="center", va="bottom",
                    fontsize=6.6, color=style.INK2, zorder=5)

    if merge_legend:
        ax2.legend([l1, l2], [left_label, right_label], loc=legend_loc, fontsize=7.0, ncol=2)

    return dict(ax_left=ax, ax_right=ax2, lines=(l1, l2))


# ------------------------------------------------------ 26. km_survival ----
def _compute_km(times: np.ndarray, events: np.ndarray):
    """Exact pure-NumPy Kaplan-Meier product-limit survival curve + Greenwood 95% CI."""
    order = np.argsort(times)
    t_s = times[order]
    e_s = events[order].astype(bool)
    uniq_t = np.unique(t_s[e_s])
    t_out = [0.0]
    s_out = [1.0]
    lo_out = [1.0]
    hi_out = [1.0]
    surv = 1.0
    var_sum = 0.0
    for ut in uniq_t:
        at_risk = int((t_s >= ut).sum())
        d = int(((t_s == ut) & e_s).sum())
        if at_risk <= 0:
            break
        surv *= (1.0 - d / at_risk)
        if at_risk > d:
            var_sum += d / (at_risk * (at_risk - d))
        se = surv * np.sqrt(var_sum)
        t_out.append(float(ut))
        s_out.append(float(surv))
        lo_out.append(float(np.clip(surv - 1.96 * se, 0.0, 1.0)))
        hi_out.append(float(np.clip(surv + 1.96 * se, 0.0, 1.0)))
    max_t = float(t_s.max()) if t_s.size else 1.0
    if t_out[-1] < max_t:
        t_out.append(max_t)
        s_out.append(s_out[-1])
        lo_out.append(lo_out[-1])
        hi_out.append(hi_out[-1])
    censor_t = t_s[~e_s]
    return np.asarray(t_out), np.asarray(s_out), np.asarray(lo_out), np.asarray(hi_out), censor_t


def km_survival(
    ax,
    groups,
    *,
    show_ci: bool = True,
    show_censor: bool = True,
    p_value: float | None = None,
    at_risk_times=None,
    xlabel: str = "Time",
    ylabel: str = "Survival / retention",
    colors=None,
) -> dict:
    """Draw stepwise Kaplan-Meier survival/retention curves with 95% CI, `+` censors & log-rank p infobox."""
    cols = [style.CYCLE[i % len(style.CYCLE)] for i in range(len(groups))] if colors is None else list(colors)
    curves_out = []
    at_risk_map = {}

    for idx, spec in enumerate(groups):
        lab = str(spec["label"])
        col = spec.get("color", cols[idx])
        if "times" in spec and "events" in spec:
            raw_t = np.asarray(spec["times"], dtype=float)
            raw_e = np.asarray(spec["events"], dtype=bool)
            t, surv, lo, hi, censor_t = _compute_km(raw_t, raw_e)
            if at_risk_times is not None:
                at_risk_map[lab] = [int((raw_t >= rt).sum()) for rt in at_risk_times]
        else:
            t = np.asarray(spec["t"], dtype=float)
            surv = np.asarray(spec["surv"], dtype=float)
            lo = np.asarray(spec["ci_lo"], dtype=float) if "ci_lo" in spec else None
            hi = np.asarray(spec["ci_hi"], dtype=float) if "ci_hi" in spec else None
            censor_t = np.asarray(spec.get("censor_t", []), dtype=float)

        if show_ci and lo is not None and hi is not None:
            ax.fill_between(t, lo, hi, step="post", color=col, alpha=0.16, lw=0, zorder=2)
        ax.step(t, surv, where="post", color=col, lw=1.75, label=lab, zorder=3)
        if show_censor and censor_t.size:
            c_idx = np.clip(np.searchsorted(t, censor_t, side="right") - 1, 0, len(surv) - 1)
            ax.plot(censor_t, surv[c_idx], marker="+", ls="none", ms=4.5, mew=1.0, color=col, zorder=4)
        curves_out.append(dict(label=lab, t=t, surv=surv))

    if p_value is not None:
        p_txt = r"log-rank $p < 0.001$" if p_value < 0.001 else rf"log-rank $p = {style.fmt_num(p_value, 3)}$"
        ax.text(0.04, 0.08, p_txt, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=7.0, color=style.INK, bbox=style.infobox(), zorder=5)

    ax.set_ylim(-0.02, 1.05)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.legend(loc="upper right", fontsize=7.0)
    return dict(curves=curves_out, at_risk=at_risk_map)


# ----------------------------------------- 27-29. Bonus Lightweight Helpers ----
def bar_strip(
    ax,
    groups,
    labels,
    *,
    colors=None,
    error: str = "sem",
    seed: int = 0,
    width: float = 0.55,
) -> dict:
    """Draw summary bars (`mean ± SEM/SD`) overlaid with jittered white-filled replicate dots."""
    if error not in ("sem", "sd"):
        raise ValueError(f"error must be 'sem' or 'sd', got {error!r}")
    arrays = [np.asarray(g, dtype=float) for g in groups]
    k = len(arrays)
    if k == 0 or len(labels) != k:
        raise ValueError("groups and labels must be non-empty and match in length")
    cols = [style.CYCLE[i % len(style.CYCLE)] for i in range(k)] if colors is None else list(colors)

    rng = np.random.default_rng(seed)
    xs = np.arange(k, dtype=float)
    means, errs = [], []
    for x0, vals, col in zip(xs, arrays, cols):
        v = vals[np.isfinite(vals)]
        m = float(v.mean())
        sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
        err = sd / np.sqrt(v.size) if error == "sem" and v.size > 0 else sd
        means.append(m)
        errs.append(err)
        ax.bar(x0, m, width=width, color=col, alpha=0.35, edgecolor=col, linewidth=1.0, zorder=2)
        ax.errorbar(x0, m, yerr=err, fmt="none", ecolor=style.INK, elinewidth=1.0, capsize=2.5, zorder=4)
        xj = x0 + rng.uniform(-0.18 * width, 0.18 * width, size=v.size)
        ax.scatter(xj, v, s=16.0, facecolors="white", edgecolors=col, linewidths=0.85, zorder=3)

    ax.set_xticks(xs)
    ax.set_xticklabels([str(l) for l in labels])
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    return dict(means=means, errors=errs)


def waterfall_bars(
    ax,
    labels,
    values,
    *,
    mode: str = "bridge",
    threshold: float | None = None,
    fmt_nd: int = 1,
) -> dict:
    """Draw a cumulative bridge waterfall (`mode='bridge'`) or sorted delta waterfall (`mode='sorted'`)."""
    if mode not in ("bridge", "sorted"):
        raise ValueError(f"mode must be 'bridge' or 'sorted', got {mode!r}")
    vals = np.asarray(values, dtype=float)
    labs = [str(l) for l in labels]
    if vals.shape != (len(labs),):
        raise ValueError("labels and values must have equal length")

    if mode == "bridge":
        n = len(vals)
        starts = np.r_[0.0, np.cumsum(vals[:-1])]
        ends = np.cumsum(vals)
        xs = np.arange(n + 1, dtype=float)
        for i in range(n):
            col = style.BLUE if vals[i] >= 0 else style.RED
            bot = min(starts[i], ends[i])
            ax.bar(xs[i], abs(vals[i]), bottom=bot, width=0.58, color=col,
                   edgecolor=style.INK, linewidth=0.65, zorder=3)
            if i < n - 1:
                ax.plot([xs[i] + 0.29, xs[i + 1] - 0.29], [ends[i], ends[i]],
                        color=style.INK2, lw=0.7, ls=style.DASH_S, zorder=2)
        total = float(ends[-1])
        ax.bar(xs[-1], abs(total), bottom=min(0.0, total), width=0.58, color=style.NAVY,
               edgecolor=style.INK, linewidth=0.75, zorder=3)
        ax.axhline(0.0, color=style.INK, lw=0.8, zorder=2)
        ax.set_xticks(xs)
        ax.set_xticklabels(labs + ["Total"])
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
        return dict(total=total, cumulative=ends)
    else:
        order = np.argsort(vals)[::-1]
        sv = vals[order]
        sl = [labs[i] for i in order]
        xs = np.arange(len(sv), dtype=float)
        cols = [style.BLUE if v >= 0 else style.RED for v in sv]
        ax.axhline(0.0, color=style.INK, lw=0.8, zorder=2)
        ax.bar(xs, sv, width=0.62, color=cols, edgecolor=style.INK, linewidth=0.55, zorder=3)
        if threshold is not None:
            ax.axhline(float(threshold), color=style.INK2, lw=0.9, ls=style.DASH_S, zorder=4)
        ax.set_xticks(xs)
        ax.set_xticklabels(sl)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
        return dict(order=order, sorted_values=sv)


def cluster_scatter(
    ax,
    x,
    y,
    clusters,
    *,
    colors=None,
    show_centroids: bool = True,
    gate: tuple[float, float, float, float] | None = None,
    fontsize: float = 7.0,
) -> dict:
    """Draw a 2D cluster/embedding scatter with halo-protected centroid labels and optional ROI gate."""
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    cl = np.asarray(clusters)
    if not (xv.shape == yv.shape == cl.shape):
        raise ValueError("x, y, and clusters must have matching shapes")

    uniq = list(dict.fromkeys(cl.tolist()))
    cols = [style.CYCLE[i % len(style.CYCLE)] for i in range(len(uniq))] if colors is None else list(colors)
    centroids = {}
    halo_pe = style.halo(lw=2.2, color=style.THEME["face"])

    for idx, name in enumerate(uniq):
        mask = cl == name
        col = cols[idx % len(cols)]
        ax.scatter(xv[mask], yv[mask], s=18, color=col, alpha=0.82,
                   edgecolors="white", linewidths=0.35, label=str(name), zorder=3)
        cx, cy = float(xv[mask].mean()), float(yv[mask].mean())
        centroids[name] = (cx, cy)
        if show_centroids:
            ax.text(cx, cy, str(name), ha="center", va="center", fontsize=fontsize,
                    fontweight="bold", color=style.INK, path_effects=halo_pe, zorder=5)

    if gate is not None:
        gx, gy, gw, gh = (float(v) for v in gate)
        ax.add_patch(Rectangle((gx, gy), gw, gh, fc="none", ec=style.NAVY, lw=1.0, ls=style.DASH_S, zorder=4))
    return dict(centroids=centroids, n_clusters=len(uniq))


# ===================================================== Phase 5 v0.5 Primitives
# ------------------------------------------------------ 30. ridge_waterfall_3d ----
def _draw_gradient_ridge(
    ax,
    xs: np.ndarray,
    y_vals: np.ndarray,
    sx: float,
    sy: float,
    color,
    panel_fc,
    alpha_top: float,
    n_grad_bands: int,
    z_base: float,
    outline_lw: float,
    outline_alpha: float,
) -> None:
    """Draw a single pure-vector occluded ridge with vertical gradient fade (0 rasters)."""
    x_s = xs + sx
    y_pos = np.clip(y_vals, 0.0, None)
    h_max = float(y_pos.max())
    # 1. Opaque panel-facecolor occluder hides earlier slices cleanly
    if h_max > 1e-6:
        ax.fill_between(x_s, sy, sy + y_pos, facecolor=panel_fc, edgecolor="none", lw=0, zorder=z_base)
        # 2. Pure-vector horizontal clipped gradient bands from baseline to peak
        n_bands = max(int(n_grad_bands), 2)
        levels = np.linspace(0.0, h_max, n_bands + 1)
        alpha_bot = max(0.04, 0.08 * alpha_top)
        for k in range(n_bands):
            h_lo = float(levels[k])
            h_hi = float(levels[k + 1])
            frac = (k + 0.5) / n_bands
            band_alpha = alpha_bot + (alpha_top - alpha_bot) * (frac ** 0.85)
            y_lo_arr = np.minimum(y_pos, h_lo)
            y_hi_arr = np.minimum(y_pos, h_hi)
            ax.fill_between(
                x_s,
                sy + y_lo_arr,
                sy + y_hi_arr,
                where=(y_pos > h_lo),
                interpolate=True,
                facecolor=color,
                edgecolor="none",
                alpha=band_alpha,
                lw=0,
                zorder=z_base + 0.05 + 0.01 * (k / n_bands),
            )
    # 3. Crisp silhouette outline
    ax.plot(x_s, sy + y_pos, color=color, lw=outline_lw, alpha=outline_alpha,
            solid_capstyle="round", solid_joinstyle="round", zorder=z_base + 0.12)


def _vector_badge_area(ok: bool, size: float = 11.0) -> DrawingArea:
    """Create a pure-vector circular green checkmark or red cross badge in point units."""
    da = DrawingArea(size, size, 0.0, 0.0)
    cx = cy = 0.5 * size
    r = 0.45 * size
    fc = "#16a34a" if ok else "#dc2626"
    da.add_artist(Circle((cx, cy), radius=r, facecolor=fc, edgecolor="none"))
    if ok:
        # 2-segment crisp checkmark polyline
        da.add_artist(Line2D(
            [cx - 0.44 * r, cx - 0.08 * r, cx + 0.48 * r],
            [cy + 0.02 * r, cy - 0.36 * r, cy + 0.38 * r],
            color="white", lw=1.35, solid_capstyle="round", solid_joinstyle="round",
        ))
    else:
        # 2-segment crisp X cross
        d = 0.38 * r
        da.add_artist(Line2D([cx - d, cx + d], [cy - d, cy + d], color="white", lw=1.35, solid_capstyle="round"))
        da.add_artist(Line2D([cx - d, cx + d], [cy + d, cy - d], color="white", lw=1.35, solid_capstyle="round"))
    return da


def ridge_waterfall_3d(
    ax,
    x,
    layers_a,
    layers_b=None,
    *,
    x_labels=None,
    true_idx=None,
    fpcl_idx=None,
    fjc_idx=None,
    fjc_label=None,
    stage_rail=False,
    stage_labels=("Pre-Brewing", "Brewing"),
    callout=None,
    deeper_arrow=False,
    ylabel="Probability",
    xlabel="Answer Class",
    right_ylabel=False,
    color_a=None,
    color_b=None,
    dx_step=0.22,
    dy_step=0.065,
    n_grad_bands=14,
    show_front_peaks=True,
    fontsize=7.5,
) -> dict:
    """Draw a 2D oblique-projected 3D layered ridge waterfall with pure-vector gradient fades (0 rasters)."""
    xs = np.asarray(x, dtype=float)
    arr_a = np.asarray(layers_a, dtype=float)
    if xs.ndim != 1 or arr_a.ndim != 2 or arr_a.shape[1] != xs.size:
        raise ValueError("x must be 1D (M,) and layers_a must be 2D (L, M)")
    n_layers, _ = arr_a.shape
    arr_b = None
    if layers_b is not None:
        arr_b = np.asarray(layers_b, dtype=float)
        if arr_b.shape != arr_a.shape:
            raise ValueError(f"layers_b shape {arr_b.shape} must match layers_a shape {arr_a.shape}")

    panel_fc = style.THEME["face"]
    ca = style.BLUE if color_a is None else color_a
    cb = style.ORANGE if color_b is None else color_b
    ca_edge = style.BLUES[2] if color_a is None else color_a
    cb_edge = style.ORANGE_DEEP if color_b is None else color_b

    style.no_grid(ax, facecolor=panel_fc)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    x_min, x_max = float(xs.min()), float(xs.max())
    x_span = max(x_max - x_min, 1.0)
    dx_tot = (n_layers - 1) * float(dx_step)
    dy_tot = (n_layers - 1) * float(dy_step)

    max_data_val = float(arr_a.max())
    if arr_b is not None:
        max_data_val = max(max_data_val, float(arr_b.max()))
    y_max = 1.0 if max_data_val <= 1.05 else float(np.ceil(max_data_val * 10.0) / 10.0)

    # Oblique floor edges (back & left subtle, front & right crisp)
    ax.plot([x_min + dx_tot, x_max + dx_tot], [dy_tot, dy_tot], color=style.LIGHT, lw=0.65, zorder=0.5)
    ax.plot([x_min, x_min + dx_tot], [0.0, dy_tot], color=style.LIGHT, lw=0.65, zorder=0.5)

    # Back-to-front painter's order (l = 0 back/earliest -> l = L-1 front/final)
    data_y_top = y_max
    for l_idx in range(n_layers):
        depth_k = n_layers - 1 - l_idx
        sx = depth_k * float(dx_step)
        sy = depth_k * float(dy_step)
        t_depth = l_idx / max(n_layers - 1, 1)
        alpha_top = 0.20 + 0.68 * (t_depth ** 1.15)
        lw_s = 0.45 + 0.65 * t_depth
        ol_alpha = 0.35 + 0.65 * t_depth
        z_slice = 2.0 + l_idx * 1.0

        # Subtle baseline floor per slice
        ax.plot([x_min + sx, x_max + sx], [sy, sy], color=style.LIGHT, lw=0.40, alpha=0.45, zorder=z_slice - 0.1)

        ya = arr_a[l_idx]
        data_y_top = max(data_y_top, sy + float(np.max(ya)))
        _draw_gradient_ridge(
            ax, xs, ya, sx, sy, ca, panel_fc, alpha_top, n_grad_bands,
            z_base=z_slice, outline_lw=lw_s, outline_alpha=ol_alpha,
        )
        if arr_b is not None:
            yb = arr_b[l_idx]
            data_y_top = max(data_y_top, sy + float(np.max(yb)))
            _draw_gradient_ridge(
                ax, xs, yb, sx, sy, cb, panel_fc, alpha_top, n_grad_bands,
                z_base=z_slice + 0.45, outline_lw=lw_s, outline_alpha=ol_alpha,
            )

    z_top = 2.0 + n_layers * 1.0 + 1.0

    # Front baseline & right oblique floor edge on top of slice bottoms
    ax.plot([x_min, x_max], [0.0, 0.0], color=style.INK, lw=0.95, zorder=z_top)
    ax.plot([x_max, x_max + dx_tot], [0.0, dy_tot], color=style.INK, lw=0.85, zorder=z_top)

    # Front-slice peak markers (white-filled, colored edge)
    front_peaks = {}
    pk_a = int(np.argmax(arr_a[-1]))
    front_peaks["a"] = (float(xs[pk_a]), float(arr_a[-1, pk_a]))
    if show_front_peaks and arr_a[-1, pk_a] > 0.04 * y_max:
        ax.plot(xs[pk_a], arr_a[-1, pk_a], marker="o", ms=5.0, mfc="white",
                mec=ca_edge, mew=1.1, ls="none", zorder=z_top + 1.5)
    if arr_b is not None:
        pk_b = int(np.argmax(arr_b[-1]))
        front_peaks["b"] = (float(xs[pk_b]), float(arr_b[-1, pk_b]))
        if show_front_peaks and arr_b[-1, pk_b] > 0.04 * y_max:
            ax.plot(xs[pk_b], arr_b[-1, pk_b], marker="o", ms=5.0, mfc="white",
                    mec=cb_edge, mew=1.1, ls="none", zorder=z_top + 1.8)

    # Bottom x-axis slanted ticks & labels
    if x_labels is not None:
        x_labs = [str(v) for v in x_labels]
        tick_xs = xs if len(x_labs) == xs.size else np.linspace(x_min, x_max, len(x_labs))
    else:
        tick_xs = xs if xs.size <= 12 else np.linspace(x_min, x_max, 6)
        x_labs = [style.fmt_num(v, 0) for v in tick_xs]

    t_scale = min(0.32, 0.045 * y_max / max(abs(float(dy_step)), 1e-4))
    tick_dx = t_scale * float(dx_step)
    tick_dy = t_scale * float(dy_step)
    for tx, tlab in zip(tick_xs, x_labs):
        ax.plot([tx, tx - tick_dx], [0.0, -tick_dy], color=style.INK, lw=0.75, zorder=z_top)
        ax.text(tx - 1.25 * tick_dx, -1.45 * tick_dy, tlab,
                ha="center", va="top", fontsize=max(fontsize - 0.5, 6.6), color=style.INK, zorder=z_top + 1)

    if xlabel:
        ax.text(0.5 * (x_min + x_max), -1.45 * tick_dy - 0.145 * y_max, str(xlabel),
                ha="center", va="top", fontsize=fontsize, color=style.INK, zorder=z_top + 1)

    # Ground-truth green upward triangle on bottom axis
    if true_idx is not None:
        t_idx = int(true_idx)
        true_x = float(tick_xs[t_idx]) if 0 <= t_idx < len(tick_xs) else float(xs[t_idx])
        ax.plot(true_x, 0.0, marker="^", ms=6.8, mfc="#22a544", mec=style.INK,
                mew=0.8, ls="none", zorder=z_top + 2.2)

    # Vertical Probability axis (left by default, or right-rear if right_ylabel=True)
    y_ticks = np.linspace(0.2 * y_max, y_max, 5)
    y_tick_len = 0.018 * x_span
    if not right_ylabel:
        ax.plot([x_min, x_min], [0.0, y_max], color=style.INK, lw=0.9, zorder=z_top)
        for yv in y_ticks:
            ax.plot([x_min - y_tick_len, x_min], [yv, yv], color=style.INK, lw=0.75, zorder=z_top)
            yl_txt = "1" if abs(yv - 1.0) < 1e-6 else style.fmt_num(yv, 1)
            ax.text(x_min - 1.4 * y_tick_len, yv, yl_txt, ha="right", va="center",
                    fontsize=max(fontsize - 0.5, 6.6), color=style.INK, zorder=z_top + 1)
        if ylabel:
            ax.text(x_min - 0.185 * x_span, 0.5 * y_max, str(ylabel), ha="center", va="center",
                    rotation=90, fontsize=fontsize, color=style.INK, zorder=z_top + 1)
    else:
        rx = x_max + dx_tot
        ax.plot([rx, rx], [dy_tot, dy_tot + y_max], color=style.INK, lw=0.9, zorder=z_top)
        for yv in y_ticks:
            ax.plot([rx, rx + y_tick_len], [dy_tot + yv, dy_tot + yv], color=style.INK, lw=0.75, zorder=z_top)
            yl_txt = "1" if abs(yv - 1.0) < 1e-6 else style.fmt_num(yv, 1)
            ax.text(rx + 1.4 * y_tick_len, dy_tot + yv, yl_txt, ha="left", va="center",
                    fontsize=max(fontsize - 0.5, 6.6), color=style.INK, zorder=z_top + 1)
        if ylabel:
            ax.text(rx + 0.185 * x_span, dy_tot + 0.5 * y_max, str(ylabel), ha="center", va="center",
                    rotation=90, fontsize=fontsize, color=style.INK, zorder=z_top + 1)
        data_y_top = max(data_y_top, dy_tot + y_max)

    # FPCL (dashed green) & FJC / No FJC (dashed red) milestone reference lines
    fpcl_green = "#146c2e"
    fjc_red = "#b91c1c"
    halo_pe = style.halo(lw=2.0, color=panel_fc)
    if fpcl_idx is not None:
        fi = int(np.clip(fpcl_idx, 0, n_layers - 1))
        dk = n_layers - 1 - fi
        sxf, syf = dk * float(dx_step), dk * float(dy_step)
        ax.plot([x_min + sxf, x_max + sxf], [syf, syf], color=fpcl_green, ls="--", lw=1.05, zorder=z_top + 0.6)
        ax.text(x_min + sxf + 0.02 * x_span, syf + 0.025 * y_max, "FPCL",
                ha="left", va="bottom", fontsize=max(fontsize - 0.4, 6.6), fontweight="bold",
                fontstyle="italic", color=fpcl_green, path_effects=halo_pe, zorder=z_top + 2.0)

    if fjc_idx is not None:
        ji = int(np.clip(fjc_idx, 0, n_layers - 1))
        dk = n_layers - 1 - ji
        sxj, syj = dk * float(dx_step), dk * float(dy_step)
        ax.plot([x_min + sxj, x_max + sxj], [syj, syj], color=fjc_red, ls="--", lw=1.05, zorder=z_top + 0.6)
        ax.text(x_min + sxj + 0.02 * x_span, syj + 0.025 * y_max, str(fjc_label or "FJC"),
                ha="left", va="bottom", fontsize=max(fontsize - 0.4, 6.6), fontweight="bold",
                fontstyle="italic", color=fjc_red, path_effects=halo_pe, zorder=z_top + 2.0)
    elif fjc_label:
        ax.text(x_min + 0.03 * x_span, 0.04 * y_max, str(fjc_label),
                ha="left", va="bottom", fontsize=max(fontsize - 0.4, 6.6), fontweight="bold",
                fontstyle="italic", color=fjc_red, path_effects=halo_pe, zorder=z_top + 2.0)

    # Oblique "Layer" label & optional gradient stage rail
    angle_deg = float(np.degrees(np.arctan2(dy_tot, max(dx_tot, 1e-6)))) if dx_tot > 0 else 0.0
    if stage_rail and dx_tot > 0:
        rail_ox = 0.088 * x_span
        rail_oy = -0.025 * y_max
        # Segmented vector gradient from early/back (yellow-green -> green) to late/front (orange -> red)
        n_seg = 40
        ts = np.linspace(0.0, 1.0, n_seg + 1)
        # t=0 at back-right (earliest), t=1 at front-left (latest)
        rx_pts = (x_max + dx_tot + rail_ox) - ts * dx_tot
        ry_pts = (dy_tot + rail_oy) - ts * dy_tot
        pts = np.column_stack([rx_pts, ry_pts]).reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        rail_cmap = LinearSegmentedColormap.from_list("stage_rail", ["#84cc16", "#16a34a", "#ea580c", "#dc2626"])
        lc = LineCollection(segs, colors=[rail_cmap(v) for v in np.linspace(0.0, 1.0, n_seg)],
                            linewidths=3.0, capstyle="round", zorder=z_top + 1.0)
        ax.add_collection(lc)

        lbl_ox = rail_ox + 0.055 * x_span
        lbl_oy = rail_oy - 0.045 * y_max
        s_pre, s_brew = str(stage_labels[0]), str(stage_labels[1])
        ax.text(x_max + 0.78 * dx_tot + lbl_ox, 0.78 * dy_tot + lbl_oy, s_pre,
                ha="center", va="top", rotation=angle_deg, rotation_mode="anchor",
                transform_rotates_text=True, fontsize=max(fontsize - 0.5, 6.6),
                fontweight="bold", fontstyle="italic", color=fpcl_green, zorder=z_top + 1.5)
        ax.text(x_max + 0.24 * dx_tot + lbl_ox, 0.24 * dy_tot + lbl_oy, s_brew,
                ha="center", va="top", rotation=angle_deg, rotation_mode="anchor",
                transform_rotates_text=True, fontsize=max(fontsize - 0.5, 6.6),
                fontweight="bold", fontstyle="italic", color=fjc_red, zorder=z_top + 1.5)
        # Compact "Layer" label tucked cleanly in the channel between right floor edge and rail
        ax.text(x_max + 0.50 * dx_tot + 0.042 * x_span, 0.50 * dy_tot - 0.025 * y_max, "Layer",
                ha="center", va="center", rotation=angle_deg, rotation_mode="anchor",
                transform_rotates_text=True, fontsize=max(fontsize - 0.7, 6.5),
                fontstyle="italic", color=style.INK2, path_effects=halo_pe, zorder=z_top + 1.2)
    elif dx_tot > 0:
        ax.text(x_max + 0.52 * dx_tot + 0.045 * x_span, 0.52 * dy_tot - 0.055 * y_max, "Layer",
                ha="center", va="top", rotation=angle_deg, rotation_mode="anchor",
                transform_rotates_text=True, fontsize=max(fontsize - 0.4, 6.6),
                fontstyle="italic", color=style.INK2, zorder=z_top + 1.2)

    # Optional faint diagonal "deeper" arrow in upper-left margin
    if deeper_arrow and dx_tot > 0:
        p_start = (x_min + 0.72 * dx_tot, data_y_top + 0.14 * y_max)
        p_end = (x_min + 0.18 * dx_tot, data_y_top + 0.14 * y_max - 0.54 * dy_tot)
        # Keep arrow cleanly above back ridges
        dy_arr = min(0.32 * dy_tot, 0.18 * y_max)
        p_start = (x_min + 0.68 * dx_tot, data_y_top + 0.05 * y_max + dy_arr)
        p_end = (x_min + 0.18 * dx_tot, data_y_top + 0.05 * y_max)
        ax.add_patch(FancyArrowPatch(
            p_start, p_end, arrowstyle="-|>", color=style.INK2, lw=0.85,
            alpha=0.72, mutation_scale=8.5, zorder=z_top + 1.0,
        ))
        ax.text(0.5 * (p_start[0] + p_end[0]) - 0.03 * x_span,
                0.5 * (p_start[1] + p_end[1]) + 0.04 * y_max,
                "deeper", ha="center", va="bottom", rotation=angle_deg, rotation_mode="anchor",
                transform_rotates_text=True, fontsize=max(fontsize - 0.6, 6.5),
                fontstyle="italic", color=style.INK2, zorder=z_top + 1.2)
        data_y_top = max(data_y_top, p_start[1] + 0.10 * y_max)

    # Compute limits before placing optional callout bubble
    x_lo = x_min - (0.24 if not right_ylabel else 0.07) * x_span
    x_hi = x_max + dx_tot + (0.31 if (stage_rail or right_ylabel) else 0.11) * x_span
    y_lo = -1.45 * tick_dy - (0.26 if xlabel else 0.12) * y_max
    y_hi = data_y_top + 0.14 * y_max

    # Optional rounded callout bubble with pure-vector checkmark / cross badge
    callout_artist = None
    if callout is not None:
        c_text = str(callout.get("text", ""))
        c_ok = bool(callout.get("ok", True))
        def_pk = front_peaks.get("b", front_peaks["a"])
        c_xy = tuple(callout.get("xy", def_pk))
        if "xybox" in callout and callout["xybox"] is not None:
            c_xybox = tuple(callout["xybox"])
        else:
            shift_x = -0.22 * x_span if c_xy[0] > x_min + 0.65 * x_span else 0.22 * x_span
            c_xybox = (c_xy[0] + shift_x, max(c_xy[1] + 0.24 * y_max, data_y_top + 0.02 * y_max))
        y_hi = max(y_hi, c_xybox[1] + 0.20 * y_max)
        c_ec = callout.get("color", cb_edge if arr_b is not None else ca_edge)

        children = []
        if c_text:
            children.append(TextArea(c_text, textprops=dict(fontsize=max(fontsize - 0.3, 6.8), color=style.INK)))
        children.append(_vector_badge_area(c_ok, size=10.5))
        packer = HPacker(children=children, align="center", pad=0.0, sep=4.0)
        callout_artist = AnnotationBbox(
            packer,
            c_xy,
            xybox=c_xybox,
            xycoords="data",
            boxcoords="data",
            frameon=True,
            pad=0.32,
            bboxprops=dict(boxstyle="round,pad=0.30", fc="white", ec=c_ec, lw=1.05),
            arrowprops=dict(arrowstyle="-", color=c_ec, lw=0.95, shrinkA=0.0, shrinkB=4.0),
            zorder=z_top + 3.0,
        )
        ax.add_artist(callout_artist)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    return dict(
        n_layers=n_layers,
        front_peaks=front_peaks,
        xlim=(x_lo, x_hi),
        ylim=(y_lo, y_hi),
        callout_artist=callout_artist,
    )


# ------------------------------------------------------ 31. peak_kde_curves ----
def peak_kde_curves(
    ax,
    x_grid,
    curves,
    *,
    focus_halfwidth=0.12,
    tail_alpha=0.38,
    tail_lw=0.95,
    core_lw=2.4,
    fill_alpha=0.18,
    show_peak_dots=True,
    show_drop_lines=True,
    legend_groups=None,
    xlabel="Normalized Layer Depth",
    ylabel="Density",
    fontsize=7.5,
) -> dict:
    """Plot peak-focused KDE curves: soft full tails, bold peak core + fill, dotted drops & grouped legend."""
    xs = np.asarray(x_grid, dtype=float)
    if xs.ndim != 1 or xs.size < 2:
        raise ValueError("x_grid must be a 1D array with at least 2 points")
    if not curves:
        raise ValueError("curves must be non-empty")

    x_lo, x_hi = float(xs[0]), float(xs[-1])
    x_mid = 0.5 * (x_lo + x_hi)
    peaks = []
    curve_meta = {}
    max_y = 0.0
    left_max, right_max = 0.0, 0.0

    for idx, spec in enumerate(curves):
        if "y" in spec and spec["y"] is not None:
            yv = np.asarray(spec["y"], dtype=float)
            if yv.shape != xs.shape:
                raise ValueError(f"Curve {spec.get('label')!r} y shape {yv.shape} != x_grid shape {xs.shape}")
        elif "samples" in spec:
            yv = _gaussian_kde_1d(np.asarray(spec["samples"], dtype=float), xs)
        else:
            raise ValueError("Each curve dict must provide 'y' or 'samples'")

        col = spec.get("color", style.CYCLE[idx % len(style.CYCLE)])
        lab = str(spec.get("label", f"Series {idx + 1}"))
        pk_i = int(np.argmax(yv))
        x_pk, y_pk = float(xs[pk_i]), float(yv[pk_i])
        peaks.append((x_pk, y_pk))
        max_y = max(max_y, y_pk)
        left_max = max(left_max, float(yv[xs <= x_mid].max()) if np.any(xs <= x_mid) else 0.0)
        right_max = max(right_max, float(yv[xs >= x_mid].max()) if np.any(xs >= x_mid) else 0.0)
        curve_meta[lab] = dict(color=col, label=lab, group=spec.get("group"), idx=idx)

        fw = spec.get("focus_window")
        if fw is not None:
            w_lo, w_hi = float(fw[0]), float(fw[1])
        else:
            w_lo, w_hi = x_pk - float(focus_halfwidth), x_pk + float(focus_halfwidth)
        w_lo = max(x_lo, w_lo)
        w_hi = min(x_hi, w_hi)

        # 1. Soft full tail curve
        ax.plot(xs, yv, color=col, lw=tail_lw, alpha=tail_alpha, zorder=2.2)

        # 2. Bold core window + translucent shaded fill down to y=0
        in_mask = (xs > w_lo) & (xs < w_hi)
        x_core = np.concatenate([[w_lo], xs[in_mask], [w_hi]])
        y_core = np.interp(x_core, xs, yv)
        ax.fill_between(x_core, 0.0, y_core, color=col, alpha=fill_alpha, lw=0, zorder=2.8)
        ax.plot(x_core, y_core, color=col, lw=core_lw, alpha=1.0, solid_capstyle="round", zorder=3.6)

        # 3. Dotted vertical drop line at peak
        if show_drop_lines:
            ax.plot([x_pk, x_pk], [0.0, y_pk], color=col, ls=":", lw=1.3, alpha=0.85, zorder=4.2)

        # 4. Bold black-outlined circular peak marker
        if show_peak_dots:
            ax.plot(x_pk, y_pk, marker="o", ms=5.8, mfc=col, mec="black", mew=0.9, ls="none", zorder=6.0)

    # Optional frameless multi-section grouped legend with centered bold section subheaders
    leg_artist = None
    if legend_groups is not None:
        if legend_groups is True:
            grouped = {}
            for spec in curves:
                gname = str(spec.get("group", "Group"))
                grouped.setdefault(gname, []).append(str(spec.get("label", "")))
            sections = list(grouped.items())
        else:
            sections = list(legend_groups)

        sec_boxes = []
        leg_fs = max(fontsize - 0.7, 6.5)
        for sec_title, items in sections:
            row_boxes = [
                TextArea(str(sec_title), textprops=dict(fontsize=leg_fs + 0.2, fontweight="bold", color=style.INK))
            ]
            item_rows = []
            for it in items:
                if isinstance(it, int):
                    meta = curve_meta[str(curves[it].get("label", f"Series {it + 1}"))]
                else:
                    meta = curve_meta[str(it)]
                sw = DrawingArea(12.0, 7.5, 0.0, 0.0)
                sw.add_artist(Line2D([1.0, 11.0], [3.75, 3.75], color=meta["color"], lw=1.9, solid_capstyle="round"))
                sw.add_artist(Circle((6.0, 3.75), radius=2.1, facecolor=meta["color"], edgecolor="black", lw=0.6))
                lbl_ta = TextArea(meta["label"], textprops=dict(fontsize=leg_fs, color=style.INK))
                item_rows.append(HPacker(children=[sw, lbl_ta], align="center", pad=0.0, sep=3.0))
            items_col = VPacker(children=item_rows, align="left", pad=0.0, sep=1.8)
            sec_boxes.append(VPacker(children=[row_boxes[0], items_col], align="center", pad=0.0, sep=2.0))

        outer = VPacker(children=sec_boxes, align="center", pad=0.0, sep=4.5)
        loc = "upper right" if right_max <= left_max else "upper left"
        leg_artist = AnchoredOffsetbox(loc=loc, child=outer, pad=0.25, borderpad=0.35, frameon=False)
        leg_artist.set_zorder(7.0)
        ax.add_artist(leg_artist)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(0.0, max_y * 1.16 if max_y > 0 else 1.0)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=fontsize + 0.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=fontsize + 0.5)
    return dict(peaks=peaks, labels=[str(c.get("label", "")) for c in curves], legend=leg_artist)


# ------------------------------------------------------ 32. grouped_trend_bars ----
def grouped_trend_bars(
    ax,
    groups,
    *,
    group_tints=None,
    bar_width=0.48,
    group_gap=0.9,
    show_diamonds=True,
    show_trend=True,
    fmt_pct=True,
    ylabel="Rate",
    ylim=None,
    fontsize=7.0,
) -> dict:
    """Draw pastel-grouped narrow bars with bar-top diamonds, dashed intra-group trends & bold value labels."""
    if not groups:
        raise ValueError("groups must be non-empty")

    default_tints = [style.PALE_BLUE, style.PALE_ORANGE, style.PALE_TEAL, style.PALE_PURPLE, style.PALE_GOLD]
    all_xs, all_labels, all_vals, group_spans = [], [], [], []
    group_draw_data = []
    cursor = 0.0

    for gi, grp in enumerate(groups):
        labs = [str(l) for l in grp["labels"]]
        vals = np.asarray(grp["values"], dtype=float)
        if len(labs) != vals.size or vals.size == 0:
            raise ValueError(f"Group {grp.get('name')!r} must have non-empty equal-length labels and values")
        cols = grp.get("colors")
        if cols is None:
            cols = [style.CYCLE[(gi + j) % len(style.CYCLE)] for j in range(vals.size)]
        else:
            cols = list(cols)
        tint = grp.get("tint")
        if tint is None:
            tint = (
                group_tints[gi % len(group_tints)]
                if group_tints is not None
                else default_tints[gi % len(default_tints)]
            )

        xs_g = cursor + np.arange(vals.size, dtype=float)
        span = (float(xs_g[0]) - 0.52, float(xs_g[-1]) + 0.52)
        group_spans.append((str(grp.get("name", "")), span[0], span[1]))
        group_draw_data.append((str(grp.get("name", "")), xs_g, vals, cols, tint, span))
        all_xs.extend(xs_g.tolist())
        all_labels.extend(labs)
        all_vals.extend(vals.tolist())
        cursor = float(xs_g[-1]) + 1.0 + float(group_gap)

    vals_arr = np.asarray(all_vals, dtype=float)
    max_v = float(vals_arr.max()) if vals_arr.size else 1.0
    min_v = min(0.0, float(vals_arr.min())) if vals_arr.size else 0.0
    is_unit_pct = bool(fmt_pct and max_v <= 1.05 and min_v >= 0.0)

    has_names = any(name for name, *_ in group_draw_data)
    if ylim is not None:
        y_lo, y_hi = float(ylim[0]), float(ylim[1])
    else:
        y_lo = min_v
        y_hi = max_v * (1.30 if has_names else 1.20) if max_v > 0 else 1.0
    y_span = max(y_hi - y_lo, 1e-6)

    for gname, xs_g, vals_g, cols_g, tint, (s0, s1) in group_draw_data:
        ax.axvspan(s0, s1, color=tint, alpha=0.52, lw=0, zorder=0.5)
        ax.bar(xs_g, vals_g, width=bar_width, color=cols_g, edgecolor="#1f2937", linewidth=0.75, zorder=2.5)
        if show_trend and vals_g.size >= 2:
            ax.plot(xs_g, vals_g, color=style.INK2, ls="--", lw=1.2, zorder=3.5)
        for xi, vi, ci in zip(xs_g, vals_g, cols_g):
            if show_diamonds:
                ax.plot(xi, vi, marker="D", ms=4.5, mfc=ci, mec="#1f2937", mew=0.75, ls="none", zorder=4.5)
            if fmt_pct:
                v_txt = f"{style.fmt_num(100.0 * vi if is_unit_pct else vi, 0)}%"
            else:
                v_txt = style.fmt_num(vi, 1)
            ax.text(xi, vi + 0.042 * y_span, v_txt, ha="center", va="bottom",
                    fontsize=fontsize, fontweight="bold", color=style.INK, zorder=5.5)
        if gname:
            ax.text(0.5 * (s0 + s1), y_hi - 0.025 * y_span, gname, ha="center", va="top",
                    fontsize=fontsize, fontweight="bold", color=style.INK2, zorder=5.5)

    ax.set_xlim(group_spans[0][1] - 0.25, group_spans[-1][2] + 0.25)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks(all_xs)
    ax.set_xticklabels(all_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=max(fontsize - 0.4, 6.5))
    if is_unit_pct:
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: style.fmt_num(100.0 * v, 0) + "%"))
    ax.grid(axis="x", visible=False)
    if ylabel:
        ax.set_ylabel(ylabel)
    return dict(xs=all_xs, group_spans=group_spans, values=vals_arr)


# ------------------------------------------------------ 33. grouped_violin_band ----
def grouped_violin_band(
    ax,
    groups,
    *,
    group_tints=None,
    band_range=None,
    band_label=None,
    band_color=None,
    band_edge=None,
    width=0.68,
    group_gap=0.9,
    ylabel="Value",
    ylim=None,
    fontsize=7.0,
) -> dict:
    """Draw pastel-grouped pure-NumPy KDE violins with white-cased dark median dashes & highlight band."""
    if not groups:
        raise ValueError("groups must be non-empty")

    default_tints = [style.PALE_BLUE, style.PALE_ORANGE, style.PALE_TEAL, style.PALE_PURPLE, style.PALE_GOLD]
    all_xs, all_labels, medians, group_spans = [], [], [], []
    group_draw_data = []
    global_lo, global_hi = np.inf, -np.inf
    cursor = 0.0

    for gi, grp in enumerate(groups):
        labs = [str(l) for l in grp["labels"]]
        samples_list = [np.asarray(s, dtype=float) for s in grp["samples"]]
        if len(labs) != len(samples_list) or len(labs) == 0:
            raise ValueError(f"Group {grp.get('name')!r} must have non-empty equal-length labels and samples")
        cols = grp.get("colors")
        if cols is None:
            cols = [style.CYCLE[(gi + j) % len(style.CYCLE)] for j in range(len(labs))]
        else:
            cols = list(cols)
        tint = grp.get("tint")
        if tint is None:
            tint = (
                group_tints[gi % len(group_tints)]
                if group_tints is not None
                else default_tints[gi % len(default_tints)]
            )

        xs_g = cursor + np.arange(len(labs), dtype=float)
        span = (float(xs_g[0]) - 0.52, float(xs_g[-1]) + 0.52)
        group_spans.append((str(grp.get("name", "")), span[0], span[1]))
        cleaned = []
        for s_arr in samples_list:
            v = s_arr[np.isfinite(s_arr)]
            if v.size == 0:
                raise ValueError("Each violin sample array must contain at least one finite value")
            cleaned.append(v)
            global_lo = min(global_lo, float(v.min()))
            global_hi = max(global_hi, float(v.max()))
        group_draw_data.append((str(grp.get("name", "")), xs_g, cleaned, cols, tint, span))
        all_xs.extend(xs_g.tolist())
        all_labels.extend(labs)
        cursor = float(xs_g[-1]) + 1.0 + float(group_gap)

    if band_range is not None:
        global_lo = min(global_lo, float(band_range[0]))
        global_hi = max(global_hi, float(band_range[1]))

    data_span = max(global_hi - global_lo, 1e-3)
    has_names = any(name for name, *_ in group_draw_data)
    if ylim is not None:
        y_lo, y_hi = float(ylim[0]), float(ylim[1])
    else:
        y_lo = max(0.0, global_lo - 0.14 * data_span) if global_lo >= 0.0 else global_lo - 0.14 * data_span
        y_hi = global_hi + (0.28 if has_names else 0.16) * data_span
    y_span = max(y_hi - y_lo, 1e-6)

    x_left = group_spans[0][1] - 0.25
    x_right = group_spans[-1][2] + (1.65 if (band_range is not None and band_label) else 0.25)

    # Full-width horizontal highlight band
    if band_range is not None:
        b_lo, b_hi = float(band_range[0]), float(band_range[1])
        b_fc = style.PALE_GOLD if band_color is None else band_color
        b_ec = style.GOLD if band_edge is None else band_edge
        ax.axhspan(b_lo, b_hi, color=b_fc, alpha=0.58, lw=0, zorder=1.0)
        ax.axhline(b_lo, color=b_ec, ls="--", lw=1.0, zorder=1.5)
        ax.axhline(b_hi, color=b_ec, ls="--", lw=1.0, zorder=1.5)
        if band_label:
            ax.text(group_spans[-1][2] + 0.14, 0.5 * (b_lo + b_hi), str(band_label),
                    ha="left", va="center", fontsize=max(fontsize - 0.2, 6.6), fontweight="bold",
                    color=style.GOLD_DEEP, zorder=5.5)

    # Pastel group spans + symmetric pure-NumPy KDE violins
    half_w = 0.46 * float(width)
    for gname, xs_g, cleaned_g, cols_g, tint, (s0, s1) in group_draw_data:
        ax.axvspan(s0, s1, color=tint, alpha=0.45, lw=0, zorder=0.5)
        for xi, vals, col in zip(xs_g, cleaned_g, cols_g):
            vmin, vmax = float(vals.min()), float(vals.max())
            med = float(np.median(vals))
            medians.append(style.r_half(med, 4))

            pad = max(0.18 * (vmax - vmin), 1e-3)
            grid = np.linspace(vmin - pad, vmax + pad, 140)
            dens = _gaussian_kde_1d(vals, grid)
            dmax = float(dens.max())
            if dmax > 0:
                scaled = (dens / dmax) * half_w
                verts = np.column_stack([
                    np.concatenate([xi - scaled, (xi + scaled)[::-1]]),
                    np.concatenate([grid, grid[::-1]]),
                ])
                ax.add_patch(Polygon(
                    verts, closed=True, facecolor=col, edgecolor="#1f2937",
                    linewidth=0.75, alpha=0.82, zorder=2.8,
                ))
                w_med = max(float(np.interp(med, grid, scaled)) * 0.72, 0.14 * float(width))
            else:
                w_med = 0.22 * float(width)

            # Thin central vertical range stem
            ax.plot([xi, xi], [vmin, vmax], color="#1f2937", lw=0.85, zorder=3.4)
            # White-cased horizontal dark median dash right inside violin belly
            ax.plot([xi - w_med, xi + w_med], [med, med], color="white", lw=3.0,
                    solid_capstyle="round", zorder=4.2)
            ax.plot([xi - 0.86 * w_med, xi + 0.86 * w_med], [med, med], color=style.INK, lw=1.4,
                    solid_capstyle="round", zorder=4.6)

        if gname:
            ax.text(0.5 * (s0 + s1), y_hi - 0.025 * y_span, gname, ha="center", va="top",
                    fontsize=fontsize, fontweight="bold", color=style.INK2, zorder=5.5)

    ax.set_xlim(x_left, x_right)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks(all_xs)
    ax.set_xticklabels(all_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=max(fontsize - 0.4, 6.5))
    ax.grid(axis="x", visible=False)
    if ylabel:
        ax.set_ylabel(ylabel)
    return dict(xs=all_xs, medians=medians, group_spans=group_spans)


# ===================================================== Phase 7 v0.7 Primitives
def _chart_renderer(fig):
    if not hasattr(fig.canvas, "get_renderer"):
        fig.canvas.draw()
    try:
        return fig.canvas.get_renderer()
    except Exception:
        fig.canvas.draw()
        return fig.canvas.get_renderer()


def _wcag_heading_ink(color, *, min_ratio: float = 4.8):
    """Darken `color` toward `style.INK` until it satisfies `min_ratio` on `style.THEME['face']`."""
    rgb = np.array(to_rgb(color), dtype=float)
    ink = np.array(to_rgb(style.INK), dtype=float)
    bg = style.THEME["face"]
    for amount in (1.0, 0.75, 0.55, 0.35):
        shade = tuple(float(v) for v in (amount * rgb + (1.0 - amount) * ink))
        if style.wcag_contrast_ratio(shade, bg) >= min_ratio:
            return shade
    return style.INK


# ------------------------------------------------------ 34. paired_bar_matrix ----
def paired_bar_matrix(
    ax,
    rows,
    cols,
    upper_vals,
    lower_vals,
    *,
    groups=None,
    ref_rows=None,
    upper_label: str = "State change",
    lower_label: str = "Score change",
    threshold: float = 50.0,
    xlabel: str = "Item-specific share (%)",
    colors=None,
    show_delta: bool | str = False,
    fontsize: float = 7.8,
) -> dict:
    """Draw a model x task small-multiples paired horizontal bar matrix on a shared 0-100% scale."""
    labels = list(rows)
    tasks = list(cols)
    for keys in (labels, tasks):
        if not keys or len(set(keys)) != len(keys) or any(not str(k).strip() for k in keys):
            raise ValueError("Use unique nonempty row and column labels")
    n, k = len(labels), len(tasks)
    a_raw = np.asarray(upper_vals, dtype=float)
    b_raw = np.asarray(lower_vals, dtype=float)
    if a_raw.shape != (n, k) or b_raw.shape != (n, k) or not (np.isfinite(a_raw).all() and np.isfinite(b_raw).all()):
        raise ValueError("Supply two finite (n_rows, n_cols) arrays for upper_vals and lower_vals")

    # Auto-handle either [0, 1] fractions or [0, 100] percentages transparently
    is_frac = float(max(a_raw.max(), b_raw.max())) <= 1.0 + 1e-9 and float(threshold) <= 1.0
    scale = 1.0 if is_frac else 100.0
    a = a_raw / scale
    b = b_raw / scale
    thr = float(threshold) / scale
    if not (np.all((0.0 <= a) & (a <= 1.0)) and np.all((0.0 <= b) & (b <= 1.0))):
        raise ValueError("upper_vals and lower_vals must lie in [0, 100] (or [0, 1] fractions)")
    if not (0.0 < thr < 1.0):
        raise ValueError("threshold must lie strictly between 0 and 100 (or 0 and 1)")

    # Normalize ref_rows (None, single str/int, or sequence of str/int)
    ref_indices: list[int] = []
    if ref_rows is not None:
        raw_refs = [ref_rows] if isinstance(ref_rows, (str, int, np.integer)) else list(ref_rows)
        for rr in raw_refs:
            if isinstance(rr, (int, np.integer)):
                idx = int(rr)
                if not (0 <= idx < n):
                    raise ValueError(f"ref_rows index {idx} out of range")
                if idx not in ref_indices:
                    ref_indices.append(idx)
            else:
                if rr not in labels:
                    raise ValueError(f"ref_rows entry {rr!r} must match an existing row label")
                idx = labels.index(rr)
                if idx not in ref_indices:
                    ref_indices.append(idx)
    ref_set = set(ref_indices)
    core = [i for i in range(n) if i not in ref_set]
    if not core:
        raise ValueError("At least one non-reference row is required")

    groups_list = [None] * n if groups is None else list(groups)
    if len(groups_list) != n:
        raise ValueError("groups length must match rows length")
    if colors is None:
        default_cols = (style.BLUE, style.RED, style.TEAL, style.GOLD, style.PURPLE, style.BLUES[2])
        colors = [default_cols[j % len(default_cols)] for j in range(k)]
    else:
        colors = list(colors)
        if len(colors) != k:
            raise ValueError("colors length must match cols length")

    if show_delta not in (False, True, "exceptions"):
        raise ValueError("show_delta must be False, True, or 'exceptions'")

    order = [*core, *ref_indices]
    breaks = [j for j in range(1, len(core)) if groups_list[core[j]] != groups_list[core[j - 1]]]
    y = np.arange(n, dtype=float)
    for j in breaks:
        y[j:] += 0.28
    row_labels = [str(labels[i]) for i in order]
    if ref_indices:
        first_ref_pos = len(core)
        y[first_ref_pos:] += 0.50
        for pos in range(first_ref_pos, n):
            row_labels[pos] = row_labels[pos].removesuffix("\u2020") + r"$\dagger$"
        ax.axhline(0.5 * (y[first_ref_pos] + y[first_ref_pos - 1]),
                   color=style.GRAY, lw=0.75, ls=style.DASH_S, zorder=2)

    for j, (start, stop) in enumerate(zip([0, *breaks], [*breaks, len(core)])):
        if j % 2 == 1:
            ax.axhspan(y[start] - 0.58, y[stop - 1] + 0.58, fc=style.THEME["region_alt"], lw=0, zorder=0)

    panel_pt = float(ax.get_position().width * ax.figure.get_size_inches()[0] * 72.0)
    display = np.full((n, k), bool(show_delta))
    if show_delta == "exceptions":
        display[:] = False
        display[core] = b[core] <= a[core]
    annotated = display.any(axis=0)

    if show_delta:
        gaps = np.where(annotated, 40.0, 16.0)
        cell_width_pt = (panel_pt - float(gaps.sum())) / k
        if cell_width_pt < 22.0:
            raise ValueError("Widen the panel to leave room for the delta columns")
        step = 1.0 + gaps / cell_width_pt
        padding = 6.0 / cell_width_pt
    else:
        step = np.full(k, 1.24)
        padding = 0.11
        cell_width_pt = panel_pt / (float(step[0]) * (k - 1) + 1.0 + 2.0 * padding)

    origins = np.r_[0.0, np.cumsum(step[:-1])]
    ax.grid(False)
    bottom = float(y[-1]) + 0.65
    ax.set(
        xlim=(-padding, panel_pt / cell_width_pt - padding),
        ylim=(bottom, bottom - (bottom + 0.55) / 0.78),
        xlabel=xlabel,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(row_labels, fontsize=fontsize)
    ax.tick_params(axis="y", length=0, pad=3.0)

    for col_i, (ox, task, col_c) in enumerate(zip(origins, tasks, colors)):
        ax.text(ox + 0.5, 0.822, str(task), transform=ax.get_xaxis_transform(),
                color=_wcag_heading_ink(col_c), ha="center", va="center", fontsize=fontsize + 0.4)
        ax.barh(y, 1.0, left=ox, height=0.82, color=style.GRAY, alpha=0.14, lw=0, zorder=1)
        ax.plot([ox + thr, ox + thr], [-0.5, float(y[-1]) + 0.5], ls=style.DOT,
                lw=0.75, color=style.INK2, alpha=0.75, zorder=2)
        for mat, offset, bh, ink in ((a, -0.21, 0.22, style.INK2), (b, 0.145, 0.35, col_c)):
            bars = ax.barh(y + offset, mat[order, col_i], height=bh, left=ox, color=ink, lw=0, zorder=3)
            for pos in range(len(core), n):
                orig_idx = order[pos]
                if mat[orig_idx, col_i] > 0:
                    bars[pos].set(facecolor=style.THEME["face"], edgecolor=ink, linewidth=0.85)

        if annotated[col_i]:
            right = ox + float(step[col_i]) - 2.0 * padding
            ax.text(right, 0.822, r"$\Delta$ (pp)", transform=ax.get_xaxis_transform(),
                    ha="right", va="center", fontsize=max(fontsize - 0.5, 6.6), color=style.INK2)
            for ry, orig_idx in zip(y, order):
                if not display[orig_idx, col_i]:
                    continue
                val_pp = (b[orig_idx, col_i] - a[orig_idx, col_i]) * 100.0
                if 0.0 < abs(val_pp) < 1e-5:
                    num = f"{val_pp:+.1g}"
                else:
                    nd = int(np.ceil(-np.log10(abs(val_pp)))) if 0.0 < abs(val_pp) < 0.1 else 1
                    num = style.fmt_num(val_pp, nd, sign=(val_pp != 0.0))
                ax.text(right, ry, f"${num}$", ha="right", va="center", fontsize=fontsize - 0.2,
                        color=style.REDS[2] if val_pp < 0 else style.INK2, zorder=4)

    if cell_width_pt < 50.0:
        ax.set_xticks([0.0, 0.5, 1.0, *(origins[1:] + 0.5)])
        ax.set_xticklabels(["0", "50", "100"] + ["50"] * (k - 1))
    else:
        ax.set_xticks((origins[:, None] + [0.0, 0.5, 1.0]).ravel())
        ax.set_xticklabels(["0", "50", "100"] * k)

    thin = Line2D([], [], color=style.INK2, lw=2.5, solid_capstyle="butt")
    thick = tuple(Line2D([], [], color=c, lw=4.0, solid_capstyle="butt") for c in colors)
    cutoff = Line2D([], [], color=style.INK2, lw=0.85, ls=style.DOT)
    handles = [thin, thick, cutoff]
    pct = 100.0 * thr
    key = [str(upper_label), str(lower_label), style.fmt_pct(pct, 0 if pct.is_integer() else 1) + " mark"]
    if ref_indices:
        handles.append(Patch(fc=style.THEME["face"], ec=style.INK2, lw=0.8))
        key.append(r"Reference$\dagger$")
    ax.legend(
        handles, key, loc="upper center", ncols=len(handles),
        columnspacing=1.0, handlelength=1.45, fontsize=max(fontsize - 0.6, 6.6),
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
    )
    return dict(
        cohort=len(core),
        n_cells=len(core) * k,
        lower_larger=int((b[core] > a[core]).sum()),
        above_threshold=int((b[core] > thr).sum()),
    )


# ------------------------------------------------------ 35. paired_divergence ----
def _gap_area(x: np.ndarray, diff: np.ndarray) -> float:
    widths = np.diff(x)
    left, right = diff[:-1], diff[1:]
    total = np.abs(left) + np.abs(right)
    area = 0.5 * widths * total
    swap = np.sign(left) * np.sign(right) < 0
    area[swap] = 0.5 * widths[swap] * (left[swap] ** 2 + right[swap] ** 2) / total[swap]
    return float(area.sum())


def paired_divergence(
    ax,
    x,
    y_a,
    y_b,
    *,
    label_a: str = "Original",
    label_b: str = "Edited",
    checkpoints: tuple[float, float] | None = None,
    shade_gap: bool = True,
    xlabel: str = "Layer",
    ylabel: str = "Candidate margin (logits)",
    digits: int = 2,
    start_note: str | None = None,
    fontsize: float = 7.8,
) -> dict:
    """Plot paired minimal-edit trajectory divergence with shaded gap, checkpoint bands & endpoint readouts."""
    xs = np.asarray(x, dtype=float)
    a = np.asarray(y_a, dtype=float)
    b = np.asarray(y_b, dtype=float)
    if xs.ndim != 1 or xs.size < 2 or not np.all(np.diff(xs) > 0):
        raise ValueError("x must be a strictly increasing 1D array with at least 2 points")
    if any(v.shape != xs.shape or not np.isfinite(v).all() for v in (xs, a, b)):
        raise ValueError("Provide finite aligned x, y_a, and y_b arrays")
    digits = int(digits)
    if digits < 0:
        raise ValueError("digits must be a nonnegative integer")

    win = xs[[0, -1]] if checkpoints is None else np.asarray(checkpoints, dtype=float)
    if win.shape != (2,) or not (win[0] < win[1]) or not np.isin(win, xs).all():
        raise ValueError("checkpoints must be two increasing sampled x values")
    start, stop = int(np.searchsorted(xs, win[0])), int(np.searchsorted(xs, win[1]))
    region = slice(start, stop + 1)
    diff = a - b
    gaps = np.abs(diff[[start, stop]])
    span = float(xs[-1] - xs[0])

    for i in (start, stop):
        neighbor = float(np.diff(xs[max(i - 1, 0):i + 2]).min())
        half = min(0.5 * neighbor, 0.028 * span)
        ax.axvspan(xs[i] - half, xs[i] + half, color=style.THEME["band"], alpha=0.78, lw=0, zorder=0.5)
    ax.axhline(0.0, color=style.INK, lw=0.75, zorder=1)
    if shade_gap:
        for mask, col in ((diff > 0, style.BLUE), (diff < 0, style.RED)):
            if mask[region].any():
                ax.fill_between(xs[region], a[region], b[region], where=mask[region],
                                interpolate=True, color=col, alpha=0.14, lw=0, zorder=2)

    distinct = np.flatnonzero(diff)
    common = int(distinct[0]) if distinct.size else xs.size
    if common < xs.size:
        tail = slice(max(common - 1, 0), None)
        for series, col, mk in ((a, style.BLUE, "o"), (b, style.RED, "s")):
            ax.plot(xs[tail], series[tail], color=col, lw=1.65, zorder=3)
            ax.plot(xs[common:], series[common:], **style.dot(col, marker=mk, ms=4.0, mew=0.65, zorder=4))
    if common:
        ax.plot(xs[:common], a[:common], zorder=4,
                **style.dot(style.INK2, ms=4.0, mew=0.65, linestyle="-", lw=1.65))

    lo, hi = min(0.0, float(a.min()), float(b.min())), max(0.0, float(a.max()), float(b.max()))
    if hi == lo:
        lo, hi = -0.5, 0.5
    height = hi - lo
    bottom, top = lo - 0.16 * height, hi + 0.24 * height
    ax.set(
        xlim=(float(xs[0]) - 0.055 * span, float(xs[-1]) + 0.235 * span),
        ylim=(bottom, top),
        xlabel=xlabel,
        ylabel=ylabel,
    )
    levels = mticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 4, 5, 10]).tick_values(lo, hi)
    ax.set_yticks(levels[(levels >= bottom + 0.025 * height) & (levels <= hi + 0.04 * height)])
    indices = np.unique(np.r_[0, np.rint(np.linspace(start, stop, 4)).astype(int), xs.size - 1])
    ticks = xs[indices]
    if ticks.size > 1 and float(np.diff(ticks).min()) < 0.09 * span:
        ticks = mticker.MaxNLocator(nbins=6).tick_values(float(xs[0]), float(xs[-1]))
        ticks = ticks[(ticks >= xs[0]) & (ticks <= xs[-1])]
    ax.set_xticks(ticks)

    a0, a1 = float(win[0]), float(win[1])
    xform = ax.get_xaxis_transform()
    ax.plot([a0, a0, a1, a1], [0.88, 0.921, 0.921, 0.88], transform=xform,
            lw=0.8, color=style.INK2, solid_capstyle="butt", zorder=5)
    gap_txt = rf"Absolute gap  ${style.fmt_num(gaps[0], digits)} \to {style.fmt_num(gaps[1], digits)}$"
    center = float(np.clip(0.5 * (a0 + a1), xs[0] + 0.24 * span, xs[-1] - 0.10 * span))
    ax.text(center, 0.921, gap_txt, transform=xform, ha="center", va="center",
            fontsize=fontsize, bbox=style.bb(), zorder=6)

    renderer = _chart_renderer(ax.figure)
    ax_w_px = float(ax.get_position().width * ax.figure.get_size_inches()[0] * ax.figure.dpi)
    ax_h_px = float(ax.get_position().height * ax.figure.get_size_inches()[1] * ax.figure.dpi)

    if start_note:
        handles = [
            Line2D([], [], label=f"${style.fmt_num(v, digits, sign=True)}$",
                   **style.dot(col, marker=mk, ms=5.0))
            for v, col, mk in ((a[start], style.BLUE, "o"), (b[start], style.RED, "s"))
        ]
        key = ax.legend(
            handles=handles, title=str(start_note), title_fontsize=fontsize - 0.2,
            fontsize=fontsize - 0.2, handletextpad=0.25, handlelength=1.0,
            columnspacing=0.7, ncols=2, loc="center",
        )
        bounds = key.get_window_extent(renderer)
        half_w = float(bounds.width) / (2.0 * max(ax_w_px, 1.0))
        half_h = float(bounds.height) / (2.0 * max(ax_h_px, 1.0))
        xlim_v = ax.get_xlim()
        u = (a0 - xlim_v[0]) / max(xlim_v[1] - xlim_v[0], 1e-6)
        cx = float(np.clip(u, half_w + 0.025, 0.98 - half_w))
        here = np.abs((xs - xlim_v[0]) / max(xlim_v[1] - xlim_v[0], 1e-6) - cx) <= half_w + 0.025
        if np.any(here):
            lower = (min(float(a[here].min()), float(b[here].min())) - bottom) / (top - bottom)
            upper = (max(float(a[here].max()), float(b[here].max())) - bottom) / (top - bottom)
        else:
            lower, upper = 0.2, 0.6
        above = (0.85 - upper) >= lower
        cy = 0.5 * (upper + 0.85) if above else 0.5 * lower
        key.set_bbox_to_anchor((cx, cy), transform=ax.transAxes)
        near = float(max(a[start], b[start]) if above else min(a[start], b[start]))
        ax.annotate(
            "", (a0, near),
            xytext=(cx, cy + (-half_h if above else half_h)),
            textcoords="axes fraction",
            arrowprops=dict(arrowstyle="-", color=style.INK2, lw=0.7, shrinkA=1.0, shrinkB=4.0),
        )

    unit = (top - bottom) * ax.figure.dpi / (72.0 * max(ax_h_px, 1.0))
    ends = (float(a[-1]), float(b[-1]))
    targets = style.repel(ends, min(23.0 * unit, 0.28 * height),
                          bounds=(bottom + 0.09 * height, top - 0.19 * height))
    for val, ty, name, ink in zip(ends, targets, (label_a, label_b), (style.BLUES[2], style.REDS[2])):
        ax.plot([xs[-1], xs[-1] + 0.04 * span], [val, ty], color=ink, lw=0.65, zorder=2)
        ax.text(
            xs[-1] + 0.055 * span, ty,
            f"{name}\n${style.fmt_num(val, digits, sign=True)}$",
            ha="left", va="center", linespacing=1.05, color=ink, fontsize=fontsize - 0.2,
            bbox=style.bb(), zorder=5,
        )

    return dict(
        common_prefix=common,
        window_gaps=gaps,
        gap_area=_gap_area(xs[region], diff[region]),
        final_gap=float(abs(diff[-1])),
    )


# ------------------------------------------------------ 36. component_bars ----
def _fmt_count(value: float, decimals: int) -> str:
    if value > 0 and style.r_half(value, decimals) == 0:
        return r"$<$" + style.fmt_num(10.0 ** (-decimals), decimals)
    integer, point, digits = style.fmt_num(value, decimals).partition(".")
    return f"{int(integer):,}" + point + digits


def component_bars(
    ax,
    labels,
    components,
    *,
    comp_labels=None,
    colors=None,
    show_totals: bool = True,
    decimals: int = 0,
    xlabel: str = "",
    fontsize: float = 7.8,
) -> dict:
    """Draw horizontal stacked count bars comparing row totals and component breakdowns on one scale."""
    data = np.asarray(components, dtype=float)
    row_labs = [str(l) for l in labels]
    if (
        data.ndim != 2
        or not data.size
        or len(row_labs) != data.shape[0]
        or not np.isfinite(data).all()
        or bool((data < 0).any())
    ):
        raise ValueError("Supply finite nonnegative 2D component values matching labels")
    nrows, ncols = data.shape
    c_labs = [f"Part {i + 1}" for i in range(ncols)] if comp_labels is None else [str(c) for c in comp_labels]
    if colors is None:
        default_cols = (style.BLUES[2], style.BLUES[0], style.REDS[2], style.REDS[0], style.TEAL, style.GOLD)
        cols = [default_cols[j % len(default_cols)] for j in range(ncols)]
    else:
        cols = list(colors)
    if len(c_labs) != ncols or len(cols) < ncols:
        raise ValueError("comp_labels and colors must cover every component column")
    decimals = int(decimals)
    if decimals < 0:
        raise ValueError("decimals must be a nonnegative integer")

    renderer = _chart_renderer(ax.figure)
    pt = 72.0 / float(ax.figure.dpi)
    width, height = (float(v) for v in (ax.get_position().size * ax.figure.get_size_inches() * 72.0))
    totals = data.sum(axis=1)

    backdrop = dict(fc=style.THEME["face"], ec="none", boxstyle="square,pad=0.15")
    total_labels = []
    if show_totals:
        total_labels = [
            ax.text(0.0, 0.0, _fmt_count(float(v), decimals), va="center",
                    fontsize=fontsize, color=style.INK, bbox=backdrop)
            for v in totals
        ]
        margin = max(float(t.get_window_extent(renderer).width) for t in total_labels) * pt + 12.0
    else:
        margin = 10.0
    if width <= margin:
        raise ValueError("Widen the axes to fit the row totals")
    units = float(totals.max() or 1.0) / (width - margin)

    counts = np.count_nonzero(data, axis=1)
    handles = []
    for j, name in enumerate(c_labs):
        active_rows = np.flatnonzero(data[:, j])
        if any(counts[i] > 1 or name != row_labs[i] for i in active_rows):
            handles.append(Patch(fc=cols[j], label=name))
    key_height = 0.0
    if handles:
        for n_col in range(len(handles), 0, -1):
            key = ax.legend(
                handles=handles, loc="upper center", ncols=n_col,
                fontsize=max(fontsize - 0.6, 6.6), columnspacing=1.15,
                handlelength=1.4, handletextpad=0.45,
            )
            if float(key.get_window_extent(renderer).width) * pt <= width - 6.0:
                break
        key_height = float(key.get_window_extent(renderer).height) * pt + 7.0

    starts = np.c_[np.zeros(nrows), data.cumsum(axis=1)[:, :-1]]
    mids = starts + 0.5 * data
    inside: dict[tuple[int, int], object] = {}
    outside: list[list[tuple[int, object]]] = [[] for _ in range(nrows)]
    for i, row in enumerate(data):
        if np.count_nonzero(row) < 2:
            continue
        for j in np.flatnonzero(row):
            t = ax.text(0.0, 0.0, _fmt_count(float(row[j]), decimals),
                        fontsize=max(fontsize - 0.3, 6.8), ha="center", va="center", zorder=4)
            if float(t.get_window_extent(renderer).width) * pt + 5.0 <= float(row[j]) / units:
                t.set_color(style.contrast_text(cols[j]))
                inside[i, int(j)] = t
            else:
                t.set_color(style.INK)
                outside[i].append((int(j), t))

    extra = np.array([13.0 if items else 0.0 for items in outside])
    pitch = (height - key_height - float(extra.sum())) / nrows
    if pitch < 14.0:
        raise ValueError("Increase the axes height for these rows and labels")
    centers = key_height + (np.arange(nrows) + 0.5) * pitch + extra.cumsum()
    bar_h = 0.66 * pitch

    for i, row in enumerate(data):
        y = float(centers[i])
        for j in np.flatnonzero(row):
            ax.barh(y, float(row[j]), left=float(starts[i, j]), height=bar_h,
                    color=cols[int(j)], edgecolor="none", zorder=2)
            if (i, int(j)) in inside:
                inside[i, int(j)].set_position((float(mids[i, j]), y))
        if show_totals:
            total = total_labels[i]
            if counts[i] == 1 and float(total.get_window_extent(renderer).width) * pt + 6.0 <= float(totals[i]) / units:
                total.set_bbox(None)
                total.set_color(style.contrast_text(cols[int(np.argmax(row))]))
                total.set_ha("center")
                total.set_position((0.5 * float(totals[i]), y))
            else:
                total.set_position((float(totals[i]) + 4.0 * units, y))
        if outside[i]:
            gap = max(float(t.get_window_extent(renderer).width) for _, t in outside[i]) * pt + 5.0
            anchors = [float(mids[i, j]) / units for j, _ in outside[i]]
            offsets = style.repel(anchors, gap, bounds=(0.5 * gap, width - 0.5 * gap))
            top = y - 0.5 * bar_h
            for (j, t), offset in zip(outside[i], offsets):
                t.set_position((float(offset) * units, top - 10.0))
                ax.plot([float(mids[i, j]), float(offset) * units], [top, top - 5.0],
                        color=style.INK2, lw=0.7, zorder=3)

    ax.set_yticks(centers)
    ax.set_yticklabels(row_labs, fontsize=fontsize)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0.0, width * units), ylim=(height, 0.0), xlabel=xlabel)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5, integer=(decimals == 0)))
    if float(totals.max()) >= 1000.0:
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
    return dict(
        totals=totals,
        component_totals=data.sum(axis=0),
        outside=[(i, j) for i, items in enumerate(outside) for j, _ in items],
    )


# ------------------------------------------------------ 37. threshold_swarm ----
def _swarm_pack(x_pt: np.ndarray, gap: float) -> np.ndarray:
    """Exact tangent-packing vertical beeswarm in point coordinates (preserves exact x)."""
    def _nearest(lower: np.ndarray, upper: np.ndarray) -> float:
        pos = 0.0
        for j in np.argsort(lower):
            if lower[j] >= pos - gap * 1e-10:
                break
            pos = max(pos, float(upper[j]))
        return pos

    order = np.argsort(x_pt, kind="stable")
    y = np.zeros(len(x_pt), dtype=float)
    start = 0
    for k, i in enumerate(order):
        while x_pt[i] - x_pt[order[start]] >= gap:
            start += 1
        near = order[start:k]
        if not len(near):
            continue
        dy = np.sqrt(np.maximum(0.0, gap * gap - (x_pt[i] - x_pt[near]) ** 2))
        lower, upper = y[near] - dy, y[near] + dy
        y[i] = min(_nearest(lower, upper), -_nearest(-upper, -lower), key=abs)
    return y - 0.5 * (float(y.min()) + float(y.max()))


def threshold_swarm(
    ax,
    values,
    *,
    groups=None,
    threshold: float = 80.0,
    threshold_label: str = "Threshold",
    colors=None,
    marker_size: float = 5.5,
    percent: bool = True,
    decimals: int | None = None,
    xlabel: str = "",
    xlim: tuple[float, float] | None = None,
    show_means: bool = False,
    show_proportion: bool = True,
    mean_decimals: int = 1,
    fontsize: float = 7.5,
) -> dict:
    """Draw a 1D vertical-dodged beeswarm preserving exact x-values against a vertical threshold line."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("values must be a nonempty 1D finite numeric array")
    if not np.isfinite(threshold) or not np.isfinite(marker_size) or marker_size <= 0:
        raise ValueError("threshold must be finite and marker_size positive")

    if groups is None:
        names, indices = ["All"], [np.arange(x.size)]
    else:
        ids = np.asarray(groups, dtype=object)
        if ids.shape != x.shape or any(g is None or g != g or not str(g).strip() for g in ids):
            raise ValueError("groups must provide one nonempty label per observation")
        names = list(dict.fromkeys(str(g) for g in ids.tolist()))
        str_ids = np.array([str(g) for g in ids.tolist()], dtype=object)
        indices = [np.flatnonzero(str_ids == name) for name in names]

    if colors is None:
        cols = (style.BLUE,) if len(indices) == 1 else (style.RED, style.BLUE, style.TEAL, style.PURPLE, style.GOLD)
    else:
        cols = tuple(colors)
        if not cols:
            raise ValueError("colors must be non-empty")

    lo, hi = min(float(x.min()), float(threshold)), max(float(x.max()), float(threshold))
    width, height = (float(v) for v in (ax.get_position().size * ax.figure.get_size_inches() * 72.0))
    if xlim is None:
        pad = (hi - lo or max(abs(hi), 1.0)) * max(0.04, marker_size / max(width, 1.0))
        xlim_v = (lo - pad, hi + pad)
    else:
        xlim_v = (float(xlim[0]), float(xlim[1]))
        if not (np.isfinite(xlim_v).all() and xlim_v[0] < xlim_v[1] and xlim_v[0] <= lo and xlim_v[1] >= hi):
            raise ValueError("xlim must include threshold and every observation")

    ax.set_xlim(*xlim_v)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    if percent:
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=decimals))
    ax.axvline(float(threshold), color=style.INK, lw=1.0, ls=style.DASH_S, zorder=1)

    above_counts = np.array([int((x[idx] >= threshold).sum()) for idx in indices])
    total_above = int((x >= threshold).sum())
    prop_above = float(total_above) / float(x.size)

    top = 3.0
    if threshold_label:
        nd = decimals
        if nd is None:
            nd = len(np.format_float_positional(float(threshold), trim="-").partition(".")[2])
        num_txt = (style.fmt_pct if percent else style.fmt_num)(float(threshold), nd)
        callout = f"{threshold_label} {num_txt}"
        if show_proportion:
            callout += f" ({total_above}/{x.size}, {style.fmt_pct(100.0 * prop_above, 0)})"
        to_right = float(threshold) < 0.5 * (xlim_v[0] + xlim_v[1])
        ax.annotate(
            callout, (float(threshold), 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(4.0 if to_right else -4.0, -4.0),
            textcoords="offset points",
            ha="left" if to_right else "right",
            va="top",
            fontsize=fontsize,
            color=style.INK,
            bbox=style.bb(),
            zorder=5,
        )
        top = 15.0

    pitch = (height - top - 3.0) / len(indices)
    if pitch < 10.0:
        raise ValueError("Increase the axes height for the requested groups")
    centers = top + (np.arange(len(indices)) + 0.5) * pitch
    ax.set_ylim(height, 0.0)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)

    means = np.array([float(x[idx].mean()) for idx in indices])
    if show_means:
        fmt_fn = style.fmt_pct if percent else style.fmt_num
        ax.set_yticks(centers)
        ax.set_yticklabels([f"{nm}\nMean {fmt_fn(m, mean_decimals)}" for nm, m in zip(names, means)],
                           fontsize=fontsize)
    elif groups is None:
        ax.set_yticks([])
    else:
        ax.set_yticks(centers)
        ax.set_yticklabels(names, fontsize=fontsize)

    for c_y in centers[1:]:
        ax.axhline(float(c_y) - 0.5 * pitch, color=style.THEME["grid"], lw=0.8, zorder=0)

    x_pt = (x - xlim_v[0]) * width / (xlim_v[1] - xlim_v[0])
    gap = 1.2 * float(marker_size)
    while True:
        offsets = [_swarm_pack(x_pt[idx], gap) for idx in indices]
        req = max(float(np.ptp(dy)) for dy in offsets) + gap
        if req <= pitch - 2.0 or gap < 1.0:
            break
        gap *= 0.97 * (pitch - 2.0) / req
    size = gap / 1.2

    y_out = np.empty_like(x)
    for i, (idx, dy) in enumerate(zip(indices, offsets)):
        y_out[idx] = centers[i] + dy
        ax.scatter(x[idx], y_out[idx], s=size * size, color=cols[i % len(cols)],
                   edgecolors="white", linewidths=0.1 * size, zorder=3)

    return dict(
        groups=names,
        counts=np.array([len(idx) for idx in indices]),
        means=means,
        at_or_above=above_counts,
        proportion_above=prop_above,
        threshold=float(threshold),
        marker_size=float(size),
        offsets=np.column_stack((x, y_out)),
    )


# ------------------------------------------------------ 38. benchmark_tracks ----
def _rate_text(fraction: float, digits: int) -> str:
    prec = max(digits, 2) if 0.0 < min(fraction, 1.0 - fraction) < 0.001 else digits
    pct = 100.0 * fraction
    while 0.0 < fraction < 1.0 and style.r_half(pct, prec) in (0.0, 100.0):
        if prec >= 6:
            return f"{pct:.9g}%"
        prec += 1
    return style.fmt_pct(pct, prec)


def benchmark_tracks(
    ax,
    labels,
    values,
    *,
    targets=None,
    near_zero_thresh: float = 2.0,
    colors=None,
    reference: str | None = None,
    value_label: str = "Method",
    target_label: str = "Random baseline",
    xlabel: str = "Score (%)",
    digits: int = 1,
    groups=None,
    column_labels: tuple[str, str] | None = None,
    fontsize: float = 7.8,
) -> dict:
    """Draw equal-length 0-100% horizontal tracks with target ticks and honest near-zero dots."""
    row_labs = [str(l) for l in labels]
    n = len(row_labs)
    if not n or len(set(row_labs)) != n or not all(k.strip() for k in row_labs):
        raise ValueError("Use unique nonempty row labels")
    if reference is not None and (reference not in row_labs or n == 1):
        raise ValueError("reference must name one existing row alongside at least one main row")

    v_raw = np.asarray(values, dtype=float)
    b_raw = None if targets is None else np.asarray(targets, dtype=float)
    if v_raw.shape != (n,) or not np.isfinite(v_raw).all():
        raise ValueError("values must be a finite 1D array matching labels")
    if b_raw is not None and (b_raw.shape != (n,) or not np.isfinite(b_raw).all()):
        raise ValueError("targets must be a finite 1D array matching labels")

    max_v = float(v_raw.max()) if b_raw is None else float(max(v_raw.max(), b_raw.max()))
    is_frac = max_v <= 1.0 + 1e-9 and float(near_zero_thresh) <= 1.0
    scale = 1.0 if is_frac else 100.0
    v = v_raw / scale
    b = None if b_raw is None else b_raw / scale
    nz_frac = float(near_zero_thresh) / scale
    if not np.all((0.0 <= v) & (v <= 1.0)) or (b is not None and not np.all((0.0 <= b) & (b <= 1.0))):
        raise ValueError("values and targets must lie in [0, 100] (or [0, 1] fractions)")

    cols = [style.BLUE] * n if colors is None else list(colors)
    if len(cols) != n:
        raise ValueError("colors length must match labels length")
    groups_list = [None] * n if groups is None else list(groups)
    if len(groups_list) != n:
        raise ValueError("groups length must match labels length")
    paired = column_labels is not None
    if paired and (b is None or len(column_labels) != 2):
        raise ValueError("column_labels requires targets and a 2-tuple of headings")

    ref_idx = row_labs.index(reference) if reference is not None else None
    main = [i for i in range(n) if i != ref_idx]
    order = main + ([] if ref_idx is None else [ref_idx])

    positions = np.arange(n, dtype=float)
    breaks = [i for i in range(1, len(main)) if groups_list[main[i]] != groups_list[main[i - 1]]]
    for i in breaks:
        positions[i:] += 0.28
    for i, (start, stop) in enumerate(zip([0, *breaks], [*breaks, len(main)])):
        if i % 2 == 1:
            ax.axhspan(positions[start] - 0.58, positions[stop - 1] + 0.58,
                       color=style.THEME["region_alt"], lw=0, zorder=-1)
    if ref_idx is not None:
        positions[-1] += 0.50
        ax.axhline(positions[-1] - 0.75, color=style.GRAY, lw=0.7, ls=style.DASH_S)

    width, height = (float(val) for val in (ax.get_position().size * ax.figure.get_size_inches() * 72.0))
    margin = 78.0 if paired else 44.0
    head = (34.0 if paired else 23.0) if b is not None else 0.0
    if width <= margin + 26.0 or height <= head + 12.0:
        raise ValueError("Increase the axes size to fit tracks and aligned rate columns")
    track_w = (width - margin) / 1.04
    right = 1.0 + margin / track_w
    value_x = 1.0 + 38.0 / track_w
    h_pt = (height - head) / (float(positions[-1]) + 1.22)
    top = -0.6 - head / h_pt

    ax.set(xlim=(-0.04, right), ylim=(float(positions[-1]) + 0.62, top), xlabel=xlabel)
    ax.set_yticks(positions)
    ax.set_yticklabels([row_labs[i] + (r"$\dagger$" if i == ref_idx else "") for i in order], fontsize=fontsize)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.grid(False)
    ax.tick_params(axis="y", length=0, pad=4.5)

    track_h = min(0.72, 14.0 / h_pt)
    bar_h = 0.69 * track_h
    if paired:
        control_x = right - 6.0 / track_w
        for lbl, cx in zip(column_labels, (value_x, control_x)):
            ax.text(cx, -0.6 - 6.0 / h_pt, str(lbl), color=style.INK,
                    fontsize=max(fontsize - 0.3, 6.6), ha="right", va="center")
        ax.plot([1.0 + 5.0 / track_w, control_x], [-0.57, -0.57], lw=0.55, color=style.GRAY)

    for gx in (0.25, 0.50, 0.75):
        ax.plot([gx, gx], [-0.40, float(positions[-1]) + 0.40], lw=0.6, color=style.GRAY,
                alpha=0.46, ls=style.DOT, zorder=1)
    ax.plot([0.0, 0.0], [-0.42, float(positions[-1]) + 0.42], color=style.GRAY, lw=0.65, zorder=2)

    tiny = (v < nz_frac) | (v * track_w < 2.0)
    for y, idx in zip(positions, order):
        col = cols[idx]
        ax.barh(y, 1.0, height=track_h, color=style.GRAY, alpha=0.18, lw=0, zorder=0)
        if tiny[idx]:
            mark = style.hollow_dot if idx == ref_idx else style.dot
            ax.plot(v[idx], y, **mark(col, ms=5.4, zorder=4))
        else:
            ax.barh(y, v[idx], height=bar_h, color="none" if idx == ref_idx else col,
                    edgecolor=col, lw=1.05 if idx == ref_idx else 0.0, zorder=2)
        if b is not None:
            for stroke, lw in ((style.THEME["face"], 2.4), (style.INK, 1.25)):
                ax.plot([b[idx], b[idx]], [y - 0.58 * track_h, y + 0.58 * track_h],
                        color=stroke, lw=lw, solid_capstyle="butt", zorder=5)
        if paired:
            ax.text(control_x, y, _rate_text(float(b[idx]), digits), ha="right", va="center",
                    color=style.INK2, fontsize=fontsize)
        ink = {to_hex(style.BLUE): style.BLUES[2], to_hex(style.RED): style.REDS[2]}.get(
            to_hex(col), _wcag_heading_ink(col)
        )
        ax.text(value_x, y, _rate_text(float(v[idx]), digits), ha="right", va="center",
                color=ink, fontsize=fontsize)

    if b is not None:
        handles = [
            Patch(facecolor=cols[main[0]], label=str(value_label)),
            Line2D([], [], color=style.INK, marker="|", ms=8.0, mew=1.5, ls="none", label=str(target_label)),
        ]
        if ref_idx is not None:
            handles.append(Patch(fc="none", ec=cols[ref_idx], lw=1.0, label=r"Reference$\dagger$"))
        ax.legend(handles=handles, ncols=len(handles), loc="upper center",
                  columnspacing=1.2, fontsize=max(fontsize - 0.5, 6.6))

    return dict(
        cohort=len(main),
        mean=float(v[main].mean()) * scale,
        points=tiny,
        above=None if b is None else int((v[main] > b[main]).sum()),
        delta_pp=None if b is None else 100.0 * (v[main] - b[main]),
    )


# ------------------------------------------------------ 39. directed_change ----
def directed_change(
    ax,
    labels,
    before,
    after,
    *,
    colors=None,
    bounds: tuple[float, float] | None = None,
    names: tuple[str, str] = ("Before", "After"),
    xlabel: str = "",
    ylabel: str = "Score (%)",
    fmt_nd: int = 1,
    suffix: str = " pp",
    sample_sizes=None,
    fontsize: float = 7.8,
) -> dict:
    """Draw before -> after directed vertical displacement arrows with signed delta annotations."""
    row_labs = [str(l) for l in labels]
    a = np.asarray(before, dtype=float)
    b = np.asarray(after, dtype=float)
    digits = int(fmt_nd)
    if digits < 0:
        raise ValueError("fmt_nd must be a nonnegative integer")
    if not row_labs or len(names) != 2 or a.shape != (len(row_labs),) or b.shape != a.shape:
        raise ValueError("Provide aligned labels, before, after, and 2 endpoint names")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("before and after must contain finite numbers")

    if sample_sizes is not None:
        ns = np.asarray(sample_sizes, dtype=float)
        if ns.shape != a.shape or not np.all(np.isfinite(ns) & (ns > 0) & (ns == np.floor(ns))):
            raise ValueError("sample_sizes must be positive integers matching labels")
        row_labs = [f"{lbl}\n$n={int(cnt)}$" for lbl, cnt in zip(row_labs, ns)]

    if bounds is None:
        vmin, vmax = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
        if vmin >= 0.0 and vmax <= 100.0:
            lo, hi = 0.0, 100.0
        else:
            pad = 0.1 * (vmax - vmin or 1.0)
            lo, hi = vmin - pad, vmax + pad
    else:
        lo, hi = float(bounds[0]), float(bounds[1])
        if not (np.isfinite([lo, hi]).all() and hi > lo
                and np.all((lo <= a) & (a <= hi) & (lo <= b) & (b <= hi))):
            raise ValueError("bounds must enclose every before/after value")

    span = hi - lo
    xs = np.arange(len(row_labs), dtype=float)
    delta = b - a
    pos_col, neg_col = (style.BLUE, style.RED) if colors is None else (colors[0], colors[1])
    pos_ink = style.BLUES[2] if colors is None else _wcag_heading_ink(pos_col)
    neg_ink = style.REDS[2] if colors is None else _wcag_heading_ink(neg_col)

    ax.set(xlim=(-0.45, len(row_labs) - 0.18), ylim=(lo - 0.14 * span, hi + 0.34 * span), ylabel=ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.set_xticks(xs)
    ax.set_xticklabels(row_labs, fontsize=fontsize)
    ax.set_yticks(np.linspace(lo, hi, 5))
    ax.tick_params(axis="x", length=0)
    ax.grid(False, axis="x")

    ax_w_pt, ax_h_pt = (float(v) for v in (ax.get_position().size * ax.figure.get_size_inches() * 72.0))
    y_scale = ax_h_pt / float(np.ptp(ax.get_ylim()))
    x_per_pt = float(np.ptp(ax.get_xlim())) / max(ax_w_pt, 1.0)

    for i, (v, w) in enumerate(zip(a, b)):
        ax.plot([i, i], [lo, hi], lw=4.0, color=style.GRAY, alpha=0.22, solid_capstyle="butt", zorder=1)
        c = pos_col if w > v else (neg_col if w < v else style.INK)
        ink = pos_ink if w > v else (neg_ink if w < v else style.INK)
        gap = abs(w - v) * y_scale
        offset = 0.0 if gap >= 6.0 else 3.0 * x_per_pt
        if gap >= 6.0:
            ax.plot([i, i], [v, w], color=c, lw=1.8, zorder=2)

        lbl_off = 8.0
        if gap >= 5.0:
            if gap >= 19.0:
                start_y, tip_y, xpos = v + 0.18 * (w - v), v + 0.68 * (w - v), float(i)
            else:
                start_y, tip_y, xpos = v, w, float(i) + 7.0 * x_per_pt
                lbl_off = 13.0
            ax.annotate(
                "", xy=(xpos, tip_y), xytext=(xpos, start_y),
                arrowprops=dict(arrowstyle="-|>", shrinkA=0.0, shrinkB=0.0,
                                mutation_scale=min(11.0, gap), color=c, lw=1.25),
                zorder=3,
            )

        ax.plot(i - offset, v, **style.dot(style.INK2, ms=5.2, zorder=4))
        ax.plot(i + offset, w, **style.dot(c, marker="s", ms=5.2, zorder=4))

        up = 1.0 if w >= v else -1.0
        for xi, val, direction, col_txt in (
            (i - offset, v, -up, style.INK2),
            (i + offset, w, up, ink),
        ):
            ax.annotate(
                f"${style.fmt_num(val, digits)}$", (xi, val),
                xytext=(0.0, 5.0 * direction), textcoords="offset points",
                ha="center", va="bottom" if direction > 0 else "top",
                fontsize=fontsize - 0.2, color=col_txt,
                bbox=dict(facecolor=style.THEME["face"], edgecolor="none", pad=0.6),
                zorder=5,
            )

        center = 0.5 * (v + w)
        prec = digits
        while delta[i] != 0.0 and prec < 6 and style.r_half(delta[i], prec) == 0.0:
            prec += 1
        sign_txt = style.fmt_num(delta[i], prec, sign=(delta[i] != 0.0))
        if delta[i] != 0.0 and style.r_half(delta[i], prec) == 0.0:
            sign_txt = f"{delta[i]:+.1g}"
        cue = (r"\uparrow\," if w > v else r"\downarrow\,") if 0.0 < gap < 5.0 else ""
        delta_label = f"${cue}{sign_txt}${suffix}".strip()
        ax.annotate(
            delta_label, (i, center), xytext=(lbl_off, 0.0), textcoords="offset points",
            color=ink, va="center", ha="left", fontsize=fontsize + 0.5,
            bbox=dict(facecolor=style.THEME["face"], edgecolor="none", pad=0.55),
            zorder=5,
        )

    end_col = pos_col if np.all(delta > 0) else (neg_col if np.all(delta < 0) else style.INK)
    handles = [
        Line2D([], [], label=str(names[0]), **style.dot(style.INK2, ms=5.2)),
        Line2D([], [], label=str(names[1]), **style.dot(end_col, marker="s", ms=5.2)),
    ]
    ax.legend(handles=handles, loc="upper center", ncols=2, fontsize=max(fontsize - 0.4, 6.8))
    return dict(deltas=delta, increased=int((delta > 0).sum()), decreased=int((delta < 0).sum()))


# ------------------------------------------------------ 40. symlog_gap_panel ----
def _wcag_bb_ink(color, *, min_ratio: float = 4.6):
    """Darken `color` toward `style.INK` until it clears `min_ratio` over `style.THEME['legend_face']`."""
    rgb = np.array(to_rgb(color), dtype=float)
    ink = np.array(to_rgb(style.INK), dtype=float)
    bg = style.THEME["legend_face"]
    for amount in (1.0, 0.80, 0.60, 0.40, 0.20):
        shade = tuple(float(v) for v in (amount * rgb + (1.0 - amount) * ink))
        if style.wcag_contrast_ratio(shade, bg) >= min_ratio:
            return shade
    return style.INK


def symlog_gap_panel(
    ax,
    x,
    series,
    *,
    ref_y=0.0,
    ref_label=None,
    ref_color=None,
    linthresh=10.0,
    ylim=None,
    yticks=None,
    ylabel="",
    xlabel="",
    gap_callout=None,
    legend=False,
) -> dict:
    """Plot multi-order-of-magnitude gap trajectories on a symlog y-axis with an optimal reference line.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    x : 1D sequence of numeric x coordinates
    series : list[dict]
        Each dict accepts: `y` (required), `label` (str), `color` (str | None),
        `text_color` (str | None), `marker` (default cycles D/s/o/^/v), `ls` ('-'),
        `label_xy` ((lx, ly) | None), `ha` ('left'), `va` ('center'), `lw`, `ms`, `fontsize`.
    ref_y : float, default 0.0
        Horizontal optimal/reference baseline drawn with bold `ref_color` (default `style.BLUE`).
    ref_label : str | dict | None
        Optional direct label for the reference line (str or dict with `text`, `xy`, `ha`, `va`).
    linthresh : float, default 10.0
        Linear-to-log transition threshold passed to `ax.set_yscale("symlog", linthresh=...)`.
    gap_callout : dict | None
        Optional vertical `<->` arrow + `style.bb()` label:
        `{"x": float, "y0": float, "y1": float, "label": str, "label_xy": (tx, ty), "color": ..., "text_color": ...}`.
    legend : bool, default False
        If True, draw a compact legend in addition to (or instead of) direct `label_xy` notes.
    """
    xs = np.asarray(x, dtype=float)
    if xs.ndim != 1 or xs.size == 0 or not np.isfinite(xs).all():
        raise ValueError("x must be a non-empty 1D finite numeric array")
    if not series:
        raise ValueError("series must be a non-empty list of dicts")
    lt = float(linthresh)
    if not np.isfinite(lt) or lt <= 0.0:
        raise ValueError("linthresh must be finite and positive")
    ry = float(ref_y)

    is_modern = style.THEME.get("style") == "modern"
    if is_modern:
        default_pairs = (
            (style.SLATE, style.SLATE_DARK),
            (style.GOLD, style.GOLD_DEEP),
            (style.RED, style.ORANGE_DEEP),
            (style.TEAL, style.TEAL_DEEP),
            (style.PURPLE, style.PURPLE_DEEP),
        )
    else:
        default_pairs = (
            ("#6f6a64", _wcag_bb_ink("#6f6a64")),
            (style.ORANGE, _wcag_bb_ink("#9e4406")),
            (style.RED, _wcag_bb_ink("#b3290b")),
            (style.TEAL, style.TEAL_DEEP),
            (style.PURPLE, style.PURPLE_DEEP),
        )
    default_markers = ("D", "s", "o", "^", "v")

    r_col = style.BLUE if ref_color is None else ref_color
    r_ink = style.BLUES[2] if ref_color is None else _wcag_bb_ink(r_col)

    ax.set_yscale("symlog", linthresh=lt)
    ax.axhline(ry, color=r_col, lw=1.6, zorder=2.0)

    all_gaps = []
    all_vals = [ry]
    for idx, spec in enumerate(series):
        if not isinstance(spec, dict) or "y" not in spec:
            raise ValueError("Each series entry must be a dict containing 'y'")
        yv = np.asarray(spec["y"], dtype=float)
        if yv.shape != xs.shape or not np.isfinite(yv).all():
            raise ValueError(f"Series {spec.get('label', idx)!r} y must be finite with shape {xs.shape}")
        all_gaps.append(yv - ry)
        all_vals.extend(yv.tolist())

        def_col, def_tcol = default_pairs[idx % len(default_pairs)]
        col = def_col if spec.get("color") is None else spec["color"]
        if spec.get("text_color") is not None:
            tcol = _wcag_bb_ink(spec["text_color"])
        elif spec.get("color") is None:
            tcol = def_tcol
        else:
            tcol = _wcag_bb_ink(col)

        mk = spec.get("marker", default_markers[idx % len(default_markers)])
        ls = spec.get("ls", "-")
        lw = float(spec.get("lw", 1.35))
        ms = float(spec.get("ms", 3.6))
        lab = spec.get("label")

        ax.plot(
            xs, yv, color=col, marker=mk, ls=ls, lw=lw, ms=ms,
            mec="white", mew=0.5, label=lab, zorder=3.0 + 0.1 * idx,
        )
        lxy = spec.get("label_xy")
        if lxy is not None and lab:
            ax.text(
                float(lxy[0]), float(lxy[1]), str(lab),
                color=tcol,
                ha=spec.get("ha", "left"),
                va=spec.get("va", "center"),
                fontsize=float(spec.get("fontsize", 7.0)),
                bbox=style.bb(),
                zorder=5.5,
            )

    if ref_label is not None:
        if isinstance(ref_label, dict):
            rl_txt = str(ref_label["text"])
            rl_x, rl_y = ref_label.get("xy", (float(xs[0]), ry - 0.34 * lt))
            rl_ha = ref_label.get("ha", "left")
            rl_va = ref_label.get("va", "center")
            rl_fs = float(ref_label.get("fontsize", 7.0))
        else:
            rl_txt = str(ref_label)
            rl_x, rl_y = float(xs[0]), ry - 0.34 * lt
            rl_ha, rl_va, rl_fs = "left", "center", 7.0
        ax.text(
            float(rl_x), float(rl_y), rl_txt,
            color=r_ink, ha=rl_ha, va=rl_va, fontsize=rl_fs,
            bbox=style.bb(), zorder=5.5,
        )

    if gap_callout is not None:
        gc = dict(gap_callout)
        gx = float(gc["x"])
        gy0, gy1 = float(gc["y0"]), float(gc["y1"])
        g_col = style.RED if gc.get("color") is None else gc["color"]
        if gc.get("text_color") is not None:
            g_ink = _wcag_bb_ink(gc["text_color"])
        elif gc.get("color") is None:
            g_ink = style.ORANGE_DEEP if is_modern else _wcag_bb_ink("#b3290b")
        else:
            g_ink = _wcag_bb_ink(g_col)
        ax.annotate(
            "", xy=(gx, gy1), xytext=(gx, gy0), zorder=4.5,
            arrowprops=dict(
                arrowstyle="<->", color=g_col, lw=0.9,
                shrinkA=1.2, shrinkB=1.2, mutation_scale=7.0,
            ),
        )
        glab = gc.get("label")
        if glab:
            tx, ty = gc.get("label_xy", (gx + 0.05 * max(float(xs.max() - xs.min()), 1.0), 0.5 * (gy0 + gy1)))
            ax.text(
                float(tx), float(ty), str(glab),
                color=g_ink,
                ha=gc.get("ha", "left"),
                va=gc.get("va", "center"),
                fontsize=float(gc.get("fontsize", 7.0)),
                bbox=style.bb(),
                zorder=5.5,
            )

    if ylim is not None:
        ax.set_ylim(float(ylim[0]), float(ylim[1]))
    else:
        lo_v = min(min(all_vals), ry - 0.6 * lt)
        hi_v = max(max(all_vals) * 2.5, ry + 1.5 * lt)
        ax.set_ylim(lo_v, hi_v)

    if yticks is not None:
        yt = [float(v) for v in yticks]
        yt_labs = [style.fmt_num(v, 0) if float(v).is_integer() else f"{v:g}" for v in yt]
        ax.set_yticks(yt)
        ax.set_yticklabels(yt_labs)

    if ylabel:
        ax.set_ylabel(str(ylabel))
    if xlabel:
        ax.set_xlabel(str(xlabel))
    if legend:
        ax.legend(loc="upper right", fontsize=6.8)

    merged_gaps = np.concatenate(all_gaps)
    return dict(
        max_gap=float(np.max(merged_gaps)),
        min_gap=float(np.min(merged_gaps)),
        n_series=len(series),
        linthresh=lt,
    )


__all__ = [
    "dumbbell_matrix",
    "recovery_curves",
    "alluvial_ribbon",
    "crossing_curves",
    "polarity_dumbbell",
    "area_product_panel",
    "state_raster",
    "group_slope",
    "p_stars",
    "sig_bracket",
    "raincloud",
    "forest_plot",
    "radar_axes",
    "radar_plot",
    "pareto_frontier",
    "ablation_deltas",
    "stacked_composition",
    "roc_panel",
    "calibration_panel",
    "confusion_matrix",
    "legend_panel",
    "hatch_legend_handles",
    "benchmark_heatmap",
    "dot_matrix",
    "volcano_plot",
    "diverging_bars",
    "ridgeline",
    "stacked_area",
    "dual_y_curves",
    "km_survival",
    "bar_strip",
    "waterfall_bars",
    "cluster_scatter",
    "ridge_waterfall_3d",
    "peak_kde_curves",
    "grouped_trend_bars",
    "grouped_violin_band",
    "paired_bar_matrix",
    "paired_divergence",
    "component_bars",
    "threshold_swarm",
    "benchmark_tracks",
    "directed_change",
    "symlog_gap_panel",
]
