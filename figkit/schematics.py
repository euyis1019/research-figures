"""Deterministic vector schematic, manifold & protocol primitives for research-figures (v0.7).

Pure Matplotlib patches + editable text (0 raster images, Type 42 PDF / native SVG text,
automatic WCAG AA text contrast via `style.contrast_text`, theme-aware across
`warm`, `cool`, and Brewing `white`).
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

if __package__:
    from . import style
else:
    import style


def setup_canvas(
    ax,
    xlim: tuple[float, float] = (0.0, 10.0),
    ylim: tuple[float, float] = (0.0, 4.0),
    *,
    facecolor=None,
    frame: bool = False,
    equal: bool = True,
):
    """Prepare a clean coordinate canvas for deterministic vector method schematics."""
    fc = "white" if facecolor is None else facecolor
    style.no_grid(ax, facecolor=fc)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    if equal:
        ax.set_aspect("equal", adjustable="box")
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(bool(frame))
        if frame:
            ax.spines[sp].set_edgecolor(style.THEME["edge"])
            ax.spines[sp].set_linewidth(0.75)
    return ax


def _box_anchors(x: float, y: float, w: float, h: float, patch) -> dict:
    cx, cy = x + 0.5 * w, y + 0.5 * h
    return dict(
        left=(x, cy),
        right=(x + w, cy),
        top=(cx, y + h),
        bottom=(cx, y),
        center=(cx, cy),
        bounds=(x, y, w, h),
        patch=patch,
    )


def stage_band(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str | None = None,
    *,
    fc=None,
    ec=None,
    ls: str = "--",
    lw: float = 0.8,
    radius: float = 0.14,
    title_fontsize: float = 7.5,
    zorder: int = 1,
) -> dict:
    """Draw a subtle rounded grouping container behind a schematic stage."""
    fill = style.THEME["region_alt"] if fc is None else fc
    edge = style.THEME["dark"] if ec is None else ec
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fill,
        edgecolor=edge,
        linestyle=ls,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if title:
        ax.text(
            x + 0.5 * w, y + h - 0.12, title,
            ha="center", va="top", fontsize=title_fontsize, color=style.INK2, zorder=zorder + 1,
        )
    return _box_anchors(x, y, w, h, patch)


def flow_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    subtext: str | None = None,
    fc=None,
    ec=None,
    text_color=None,
    lw: float = 0.95,
    radius: float = 0.14,
    fontsize: float = 8.0,
    sub_fontsize: float = 6.8,
    fontweight: str = "normal",
    zorder: int = 3,
) -> dict:
    """Draw a rounded vector module box with WCAG-safe centered text and return anchor points."""
    fill = style.THEME["legend_face"] if fc is None else fc
    edge = style.THEME["edge"] if ec is None else ec
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)

    tc = style.contrast_text(fill) if text_color is None else text_color
    cx, cy = x + 0.5 * w, y + 0.5 * h
    if subtext:
        ax.text(cx, cy + 0.18 * h, text, ha="center", va="center", fontsize=fontsize,
                fontweight=fontweight, color=tc, zorder=zorder + 1)
        sub_col = tc if tc == "white" else style.INK2
        ax.text(cx, cy - 0.21 * h, subtext, ha="center", va="center", fontsize=sub_fontsize,
                color=sub_col, zorder=zorder + 1)
    else:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize,
                fontweight=fontweight, color=tc, zorder=zorder + 1)
    return _box_anchors(x, y, w, h, patch)


def flow_node(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    radius: float = 0.22,
    fc=None,
    ec=None,
    text_color=None,
    lw: float = 0.9,
    fontsize: float = 8.0,
    zorder: int = 4,
) -> dict:
    """Draw a circular operator node (e.g., '+', 'x', 'concat') centered at (x, y)."""
    fill = "white" if fc is None else fc
    edge = style.THEME["edge"] if ec is None else ec
    patch = Circle((x, y), radius=radius, facecolor=fill, edgecolor=edge, linewidth=lw, zorder=zorder)
    ax.add_patch(patch)
    tc = style.contrast_text(fill) if text_color is None else text_color
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=tc, zorder=zorder + 1)
    return dict(
        left=(x - radius, y),
        right=(x + radius, y),
        top=(x, y + radius),
        bottom=(x, y - radius),
        center=(x, y),
        patch=patch,
    )


def flow_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    label: str | None = None,
    color=None,
    lw: float = 1.0,
    ls: str = "-",
    rad: float = 0.0,
    arrowstyle: str = "-|>",
    mutation_scale: float = 10.0,
    label_offset: tuple[float, float] = (0.0, 0.16),
    fontsize: float = 7.0,
    zorder: int = 4,
):
    """Draw a straight or curved vector arrow between two points, with optional midpoint label."""
    col = style.INK if color is None else color
    conn = f"arc3,rad={rad:g}" if rad else "arc3,rad=0"
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle=arrowstyle,
        connectionstyle=conn,
        color=col,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=mutation_scale,
        shrinkA=2.0,
        shrinkB=2.0,
        zorder=zorder,
    )
    ax.add_patch(arrow)
    txt = None
    if label:
        mx = 0.5 * (start[0] + end[0]) + float(label_offset[0])
        my = 0.5 * (start[1] + end[1]) + float(label_offset[1])
        txt = ax.text(
            mx, my, label,
            ha="center", va="center", fontsize=fontsize, color=col,
            bbox=dict(boxstyle="round,pad=0.14", fc=ax.get_facecolor(), ec="none", alpha=0.92),
            zorder=zorder + 1,
        )
    return arrow, txt


def tensor_stack(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    n: int = 3,
    dx: float = 0.14,
    dy: float = 0.11,
    fc=None,
    ec=None,
    label: str = "",
    text_color=None,
    lw: float = 0.85,
    radius: float = 0.12,
    fontsize: float = 7.5,
    fontweight: str = "bold",
    zorder: int = 3,
) -> dict:
    """Draw a pure-vector stack of `n` offset tensor/layer cards with WCAG-safe label and edge anchors."""
    if n < 1:
        raise ValueError("n must be >= 1")
    fill = style.PALE_BLUE if fc is None else fc
    edge = style.BLUES[2] if ec is None else ec
    back_fill = style.THEME["legend_face"]

    patches = []
    for k in range(n - 1, -1, -1):
        px = float(x) + k * float(dx)
        py = float(y) + k * float(dy)
        card = FancyBboxPatch(
            (px, py), float(w), float(h),
            boxstyle=f"round,pad=0.02,rounding_size={radius}",
            facecolor=fill if k == 0 else back_fill,
            edgecolor=edge,
            linewidth=lw,
            zorder=zorder - 0.1 * k,
        )
        ax.add_patch(card)
        patches.append(card)

    txt = None
    if label:
        tc = style.contrast_text(fill) if text_color is None else text_color
        txt = ax.text(
            float(x) + 0.5 * float(w),
            float(y) + 0.5 * float(h),
            label,
            ha="center", va="center", fontsize=fontsize, fontweight=fontweight,
            color=tc, linespacing=1.15, zorder=zorder + 1,
        )

    total_w = float(w) + (n - 1) * float(dx)
    total_h = float(h) + (n - 1) * float(dy)
    out = _box_anchors(float(x), float(y), total_w, total_h, patches[-1])
    out["front_bounds"] = (float(x), float(y), float(w), float(h))
    out["patches"] = patches
    out["label_artist"] = txt
    return out


# ===================================================== Phase 4 v0.4 Primitives
# ------------------------------------------------------ manifold_contour ----
def _kde_2d(points: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Pure-NumPy isotropic Silverman 2D Gaussian KDE on meshgrid (gx, gy)."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    sx = float(np.std(pts[:, 0], ddof=1)) if n > 1 else 1.0
    sy = float(np.std(pts[:, 1], ddof=1)) if n > 1 else 1.0
    hx = max(1.06 * sx * (n ** (-1.0 / 6.0)), 1e-3)
    hy = max(1.06 * sy * (n ** (-1.0 / 6.0)), 1e-3)
    dx = (gx[..., None] - pts[None, None, :, 0]) / hx
    dy = (gy[..., None] - pts[None, None, :, 1]) / hy
    return np.exp(-0.5 * (dx * dx + dy * dy)).mean(axis=-1)


def manifold_contour(
    ax,
    clouds,
    *,
    labels=None,
    colors=None,
    trajectory=None,
    shortcut=None,
    milestones=None,
    levels: int = 4,
    grid_n: int = 60,
    fontsize: float = 7.0,
) -> dict:
    """Draw 2D pure-NumPy dual-manifold KDE contours + faint clouds + trajectory vs. dashed shortcut."""
    arrs = [np.asarray(c, dtype=float) for c in clouds]
    if not arrs:
        raise ValueError("clouds must be non-empty")
    all_pts = np.vstack(arrs)
    pad_x = 0.14 * (float(all_pts[:, 0].max() - all_pts[:, 0].min()) or 1.0)
    pad_y = 0.14 * (float(all_pts[:, 1].max() - all_pts[:, 1].min()) or 1.0)
    x_lo, x_hi = float(all_pts[:, 0].min()) - pad_x, float(all_pts[:, 0].max()) + pad_x
    y_lo, y_hi = float(all_pts[:, 1].min()) - pad_y, float(all_pts[:, 1].max()) + pad_y
    gx, gy = np.meshgrid(np.linspace(x_lo, x_hi, grid_n), np.linspace(y_lo, y_hi, grid_n))

    default_cols = [style.RED, style.BLUE, style.TEAL, style.PURPLE]
    cols = [default_cols[i % len(default_cols)] for i in range(len(arrs))] if colors is None else list(colors)
    halo_pe = style.halo(lw=2.2, color=style.THEME["face"])

    for idx, (pts, col) in enumerate(zip(arrs, cols)):
        ax.scatter(pts[:, 0], pts[:, 1], s=10, color=col, alpha=0.18, edgecolors="none", zorder=1.5)
        zz = _kde_2d(pts, gx, gy)
        lv = np.quantile(zz[zz > 0], np.linspace(0.68, 0.96, max(int(levels), 2)))
        lv = np.unique(lv)
        if lv.size >= 2:
            ax.contour(gx, gy, zz, levels=lv, colors=[col], linewidths=0.85, alpha=0.55, zorder=2.5)
        if labels is not None and idx < len(labels) and labels[idx]:
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].max()) + 0.04 * (y_hi - y_lo)
            ink = style.REDS[2] if col == style.RED else (style.BLUES[2] if col == style.BLUE else style.INK)
            ax.text(cx, cy, str(labels[idx]), ha="center", va="bottom",
                    fontsize=fontsize, fontweight="bold", color=ink, path_effects=halo_pe, zorder=6)

    if shortcut is not None:
        sc = np.asarray(shortcut, dtype=float)
        ax.plot(sc[:, 0], sc[:, 1], color=style.REDS[2], lw=1.4, ls=style.DASH_S, zorder=4)
        if len(sc) >= 2:
            ax.add_patch(FancyArrowPatch(
                tuple(sc[-2]), tuple(sc[-1]), arrowstyle="-|>",
                color=style.REDS[2], lw=1.4, mutation_scale=10.0, zorder=4.5,
            ))

    if trajectory is not None:
        tr = np.asarray(trajectory, dtype=float)
        ax.plot(tr[:, 0], tr[:, 1], color=style.BLUES[2], lw=1.9, ls="-", zorder=4.2)
        if len(tr) >= 2:
            ax.add_patch(FancyArrowPatch(
                tuple(tr[-2]), tuple(tr[-1]), arrowstyle="-|>",
                color=style.BLUES[2], lw=1.9, mutation_scale=11.0, zorder=4.6,
            ))

    if milestones:
        for mx, my, mlab in milestones:
            ax.plot(mx, my, marker="*", ms=8.5, color=style.GOLD, mec=style.INK, mew=0.65, ls="none", zorder=5.5)
            ax.text(mx, my - 0.07 * (y_hi - y_lo), str(mlab), ha="center", va="top",
                    fontsize=fontsize - 0.2, color=style.INK, bbox=style.bb(), zorder=6)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi + 0.08 * (y_hi - y_lo))
    return dict(n_clouds=len(arrs), xlim=(x_lo, x_hi), ylim=(y_lo, y_hi))


# ------------------------------------------------------ protocol_timeline ----
def protocol_timeline(
    ax,
    stages,
    *,
    arrows: bool = True,
    brackets=None,
    fontsize: float = 7.2,
) -> dict:
    """Draw a deterministic vector experimental / training protocol timeline with optional stage brackets."""
    n = len(stages)
    if n == 0:
        raise ValueError("stages must be non-empty")
    setup_canvas(ax, xlim=(-0.6, n - 0.4), ylim=(-1.35, 1.35), facecolor=style.THEME["face"], frame=False, equal=False)

    xs = np.arange(n, dtype=float)
    ax.plot([xs[0], xs[-1]], [0.0, 0.0], color=style.MID, lw=1.6, zorder=1)

    anchors = []
    box_w, box_h = 0.74, 0.72
    for i, item in enumerate(stages):
        if isinstance(item, dict):
            lab = str(item["label"])
            sub = item.get("sub")
            t_tag = item.get("time", "")
            hi = bool(item.get("highlight", False))
            fc = item.get("color", style.BLUES[2] if hi else style.THEME["legend_face"])
            ec = style.BLUES[2] if hi else style.THEME["edge"]
        else:
            t_tag, lab = str(item[0]), str(item[1])
            sub = str(item[2]) if len(item) > 2 else None
            fc, ec = style.THEME["legend_face"], style.THEME["edge"]

        box = flow_box(
            ax, xs[i] - 0.5 * box_w, -0.5 * box_h, box_w, box_h,
            lab, subtext=sub, fc=fc, ec=ec, fontsize=fontsize, sub_fontsize=max(fontsize - 0.6, 6.4),
            fontweight="bold" if fc == style.BLUES[2] else "normal", radius=0.10, zorder=3,
        )
        anchors.append(box)
        if t_tag:
            ax.text(xs[i], 0.5 * box_h + 0.16, t_tag, ha="center", va="bottom",
                    fontsize=fontsize - 0.4, fontweight="bold", color=style.INK2, zorder=4)
        if arrows and i < n - 1:
            flow_arrow(ax, (xs[i] + 0.5 * box_w + 0.02, 0.0), (xs[i + 1] - 0.5 * box_w - 0.02, 0.0),
                       color=style.INK, lw=1.0, mutation_scale=8.5, zorder=4)

    if brackets:
        yb = -0.5 * box_h - 0.24
        for blab, i0, i1 in brackets:
            x0 = xs[int(i0)] - 0.45 * box_w
            x1 = xs[int(i1)] + 0.45 * box_w
            ax.plot([x0, x0, x1, x1], [yb + 0.10, yb, yb, yb + 0.10], color=style.NAVY, lw=0.9, zorder=3)
            ax.text(0.5 * (x0 + x1), yb - 0.08, str(blab), ha="center", va="top",
                    fontsize=fontsize - 0.3, fontweight="bold", color=style.NAVY, zorder=4)

    return dict(anchors=anchors, n_stages=n)


# ------------------------------------------------------ density_shift ----
def density_shift(
    ax,
    x,
    curves,
    *,
    labels=None,
    gap_pair=None,
    colors=None,
    fill_alpha: float = 0.22,
    fontsize: float = 7.0,
) -> dict:
    """Draw a 1D overlaid distribution-shift schematic with optional vertical `<->` divergence gap."""
    xs = np.asarray(x, dtype=float)
    ys_list = [np.asarray(c, dtype=float) for c in curves]
    k = len(ys_list)
    default_cols = [style.GRAY, style.RED, style.BLUE, style.TEAL]
    cols = [default_cols[i % len(default_cols)] for i in range(k)] if colors is None else list(colors)

    for i, (yv, col) in enumerate(zip(ys_list, cols)):
        lab = str(labels[i]) if (labels is not None and i < len(labels)) else None
        ax.fill_between(xs, 0.0, yv, color=col, alpha=fill_alpha, lw=0, zorder=2 + 0.1 * i)
        ax.plot(xs, yv, color=col, lw=1.7, label=lab, zorder=3 + 0.1 * i)

    gap_val = None
    if gap_pair is not None:
        x_star, idx_a, idx_b, gap_label = gap_pair
        ya = float(np.interp(float(x_star), xs, ys_list[int(idx_a)]))
        yb = float(np.interp(float(x_star), xs, ys_list[int(idx_b)]))
        gap_val = abs(yb - ya)
        ax.axvline(float(x_star), color=style.INK2, lw=0.85, ls=style.DOT, zorder=2.5)
        ax.annotate(
            "", xy=(float(x_star), yb), xytext=(float(x_star), ya),
            arrowprops=dict(arrowstyle="<->", color=style.INK, lw=1.1, mutation_scale=8.5),
            zorder=5,
        )
        x_span = float(xs.max() - xs.min()) or 1.0
        ax.text(float(x_star) + 0.03 * x_span, 0.5 * (ya + yb), str(gap_label),
                ha="left", va="center", fontsize=fontsize, fontweight="bold",
                color=style.INK, bbox=style.bb(), zorder=6)

    if labels is not None:
        ax.legend(loc="upper right", fontsize=fontsize - 0.2)
    ax.set_ylim(bottom=0.0)
    return dict(n_curves=k, gap=gap_val)


# ----------------------------------------- ML Architecture Icon Primitives ----
def trapezoid_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    direction: str = "narrow_right",
    taper: float = 0.22,
    fc=None,
    ec=None,
    text_color=None,
    lw: float = 0.95,
    fontsize: float = 7.6,
    fontweight: str = "normal",
    zorder: int = 3,
) -> dict:
    """Draw a vector trapezoid encoder/decoder/projector block with standard edge anchors."""
    if direction not in ("narrow_right", "widen_right", "narrow_up", "widen_up"):
        raise ValueError(f"Unknown direction {direction!r}")
    t = float(np.clip(taper, 0.05, 0.40))
    if direction == "narrow_right":
        verts = [(x, y), (x + w, y + t * h), (x + w, y + (1 - t) * h), (x, y + h)]
    elif direction == "widen_right":
        verts = [(x, y + t * h), (x + w, y), (x + w, y + h), (x, y + (1 - t) * h)]
    elif direction == "narrow_up":
        verts = [(x, y), (x + w, y), (x + (1 - t) * w, y + h), (x + t * w, y + h)]
    else:
        verts = [(x + t * w, y), (x + (1 - t) * w, y), (x + w, y + h), (x, y + h)]

    fill = style.PALE_BLUE if fc is None else fc
    edge = style.BLUES[2] if ec is None else ec
    patch = Polygon(verts, closed=True, facecolor=fill, edgecolor=edge, linewidth=lw, zorder=zorder)
    ax.add_patch(patch)
    tc = style.contrast_text(fill) if text_color is None else text_color
    ax.text(x + 0.5 * w, y + 0.5 * h, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=tc, zorder=zorder + 1)
    return _box_anchors(x, y, w, h, patch)


def mlp_icon(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    layers=(3, 4, 3),
    *,
    fc=None,
    ec=None,
    edge_color=None,
    node_r: float | None = None,
    label: str | None = None,
    fontsize: float = 6.8,
    zorder: int = 3,
) -> dict:
    """Draw a compact vector multi-layer perceptron icon with fully connected layer edges."""
    fill = style.PALE_BLUE if fc is None else fc
    n_ec = style.BLUES[2] if ec is None else ec
    l_col = style.MID if edge_color is None else edge_color
    nl = len(layers)
    xs = np.linspace(x + 0.14 * w, x + 0.86 * w, nl)
    max_n = max(layers)
    r = min(0.08 * w, 0.34 * h / max(max_n, 1)) if node_r is None else float(node_r)

    coords = []
    for lx, cnt in zip(xs, layers):
        ys = [y + 0.5 * h] if cnt == 1 else np.linspace(y + 0.18 * h, y + 0.82 * h, cnt)
        coords.append([(float(lx), float(ly)) for ly in ys])

    for c0, c1 in zip(coords[:-1], coords[1:]):
        for p0 in c0:
            for p1 in c1:
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=l_col, lw=0.55, alpha=0.65, zorder=zorder)

    patches = []
    for layer_pts in coords:
        for px, py in layer_pts:
            circ = Circle((px, py), radius=r, facecolor=fill, edgecolor=n_ec, linewidth=0.75, zorder=zorder + 0.5)
            ax.add_patch(circ)
            patches.append(circ)

    if label:
        ax.text(x + 0.5 * w, y - 0.12 * h, label, ha="center", va="top",
                fontsize=fontsize, color=style.INK2, zorder=zorder + 1)
    out = _box_anchors(x, y, w, h, patches[-1] if patches else None)
    out["patches"] = patches
    return out


def feature_bar(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    segments: int = 4,
    *,
    colors=None,
    orient: str = "v",
    ec=None,
    label: str | None = None,
    fontsize: float = 6.8,
    zorder: int = 3,
) -> dict:
    """Draw a multi-segment vector feature / concatenated embedding bar."""
    if orient not in ("v", "h"):
        raise ValueError(f"orient must be 'v' or 'h', got {orient!r}")
    cols = [style.CYCLE[i % len(style.CYCLE)] for i in range(segments)] if colors is None else list(colors)
    edge = style.INK if ec is None else ec
    patches = []
    for i in range(segments):
        if orient == "v":
            sh = h / segments
            r = Rectangle((x, y + i * sh), w, sh, fc=cols[i % len(cols)], ec="white", lw=0.5, zorder=zorder)
        else:
            sw = w / segments
            r = Rectangle((x + i * sw, y), sw, h, fc=cols[i % len(cols)], ec="white", lw=0.5, zorder=zorder)
        ax.add_patch(r)
        patches.append(r)
    frame = Rectangle((x, y), w, h, fc="none", ec=edge, lw=0.85, zorder=zorder + 0.5)
    ax.add_patch(frame)
    if label:
        ax.text(x + 0.5 * w, y - 0.12 * h, label, ha="center", va="top",
                fontsize=fontsize, color=style.INK2, zorder=zorder + 1)
    out = _box_anchors(x, y, w, h, frame)
    out["patches"] = patches
    return out


def matrix_icon(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    matrix=None,
    *,
    cmap=None,
    ec=None,
    label: str | None = None,
    fontsize: float = 6.8,
    zorder: int = 3,
) -> dict:
    """Draw a miniature 100% pure-vector colored matrix/similarity-loss icon (0 raster)."""
    arr = np.eye(4) * 0.85 + 0.12 if matrix is None else np.asarray(matrix, dtype=float)
    nrows, ncols = arr.shape
    cm = style.tint_cmap("blue") if cmap is None else (style.tint_cmap(cmap) if isinstance(cmap, str) else cmap)
    lo, hi = float(arr.min()), float(arr.max())
    norm = Normalize(vmin=lo, vmax=hi if hi > lo else lo + 1.0)
    cw, ch = w / ncols, h / nrows
    patches = []
    for i in range(nrows):
        for j in range(ncols):
            ry = y + (nrows - 1 - i) * ch
            r = Rectangle((x + j * cw, ry), cw, ch, fc=cm(norm(arr[i, j])), ec="white", lw=0.45, zorder=zorder)
            ax.add_patch(r)
            patches.append(r)
    frame = Rectangle((x, y), w, h, fc="none", ec=style.INK if ec is None else ec, lw=0.85, zorder=zorder + 0.5)
    ax.add_patch(frame)
    if label:
        ax.text(x + 0.5 * w, y - 0.14 * h, label, ha="center", va="top",
                fontsize=fontsize, color=style.INK2, zorder=zorder + 1)
    out = _box_anchors(x, y, w, h, frame)
    out["patches"] = patches
    return out


def token_strip(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    tokens,
    *,
    fc=None,
    ec=None,
    highlight_idx=None,
    fontsize: float = 6.8,
    zorder: int = 3,
) -> dict:
    """Draw a horizontal strip of discrete token cells with optional highlighted indices."""
    n = len(tokens)
    if n == 0:
        raise ValueError("tokens must be non-empty")
    hi_set = set() if highlight_idx is None else set(highlight_idx)
    base_fc = style.THEME["legend_face"] if fc is None else fc
    edge = style.THEME["edge"] if ec is None else ec
    cw = w / n
    patches = []
    for i, tok in enumerate(tokens):
        cell_fc = style.PALE_BLUE if i in hi_set else base_fc
        cell_ec = style.BLUES[2] if i in hi_set else edge
        r = Rectangle((x + i * cw, y), cw, h, fc=cell_fc, ec=cell_ec, lw=0.8, zorder=zorder)
        ax.add_patch(r)
        patches.append(r)
        ax.text(x + (i + 0.5) * cw, y + 0.5 * h, str(tok), ha="center", va="center",
                fontsize=fontsize, fontweight="bold" if i in hi_set else "normal",
                color=style.contrast_text(cell_fc), zorder=zorder + 1)
    out = _box_anchors(x, y, w, h, patches[-1])
    out["patches"] = patches
    return out


def roi_frame(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    label: str | None = None,
    ec=None,
    lw: float = 1.0,
    ls: str = "--",
    fontsize: float = 6.8,
    zorder: int = 5,
) -> dict:
    """Draw a crisp dashed region-of-interest highlight box on any data or schematic axes."""
    edge = style.NAVY if ec is None else ec
    patch = Rectangle((x, y), w, h, fc="none", ec=edge, lw=lw, ls=ls, zorder=zorder)
    ax.add_patch(patch)
    if label:
        ax.text(x + 0.04 * w, y + h + 0.04 * h, str(label), ha="left", va="bottom",
                fontsize=fontsize, fontweight="bold", color=edge, bbox=style.bb(), zorder=zorder + 0.5)
    return _box_anchors(x, y, w, h, patch)


# ----------------------------------------- 16. subspace_projection (T44) ----
def _get_renderer(fig):
    if not hasattr(fig.canvas, "get_renderer"):
        fig.canvas.draw()
    try:
        return fig.canvas.get_renderer()
    except Exception:
        fig.canvas.draw()
        return fig.canvas.get_renderer()


def _subspace_geometry(h1, h2, transform, normal):
    vectors = np.asarray([h1, h2], dtype=float)
    matrix = np.asarray(transform, dtype=float)
    n = np.asarray(normal, dtype=float)
    if (
        vectors.shape != (2, 3)
        or matrix.shape != (3, 3)
        or n.shape != (3,)
        or not all(np.isfinite(a).all() for a in (vectors, matrix, n))
    ):
        raise ValueError("Expected two finite 3-vectors, a finite 3x3 transform, and a finite 3-normal")
    n_norm = float(np.linalg.norm(n))
    if n_norm <= 0:
        raise ValueError("The plane normal must be nonzero")
    n = n / n_norm
    projector = np.eye(3) - np.outer(n, n)
    projected = vectors @ projector
    heights = vectors @ n
    tol = 1e-10 * float(np.linalg.norm(vectors))
    if float(np.linalg.norm(projected[0] - projected[1])) > tol or float(np.linalg.norm(projected[0])) <= tol:
        raise ValueError("The two state vectors must share the same nonzero orthogonal projection onto S")
    if float(heights.min()) >= -tol or float(heights.max()) <= tol:
        raise ValueError("Choose state vectors on opposite sides of the subspace plane S")
    mapped = vectors @ matrix.T
    targets = mapped @ projector
    distance = float(np.linalg.norm(targets[0] - targets[1]))
    return dict(
        projector=projector,
        projection=projected[0],
        normal=n,
        heights=heights,
        normal_components=np.outer(heights, n),
        transformed=mapped,
        transformed_projections=targets,
        projected_distance=distance,
        separated=distance > 1e-10 * float(np.linalg.norm(mapped)),
    )


def _subspace_view(stats, width: float, height: float):
    p, n = stats["projection"], stats["normal"]
    length = float(np.linalg.norm(p))
    ex = p / length
    ey = np.cross(n, ex)
    xy = stats["transformed_projections"] @ np.stack((ex, ey)).T / length
    if xy[0, 1] < xy[1, 1]:
        xy[:, 1] *= -1.0
    lo = np.minimum([-0.46, -1.03], xy.min(axis=0) - [0.38, 0.55])
    hi = np.maximum([1.95, 1.09], xy.max(axis=0) + [0.38, 0.55])
    z = stats["heights"]
    z = z * np.sign(z[0]) * 1.16 / float(np.max(np.abs(z)))
    camera = np.array([[1.0, -0.11], [0.50, 0.31]])
    corners = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]]) @ camera
    p2 = camera[0]
    tips = p2 + np.column_stack((np.zeros(2), z))
    py = 19.0 + (height - 49.0) * float(np.clip(-z[1] / (z[0] - z[1]), 0.45, 0.55))
    sy = min(
        (py - 19.0) / float(-z[1]),
        (height - 30.0 - py) / float(z[0]),
        0.26 * height / float(max(np.max(np.abs(corners[:, 1] - p2[1])), 1e-6)),
    )
    span_x = float(np.ptp(corners[:, 0])) or 1.0
    scale = np.array([0.80 * width / span_x, sy])
    origin = np.array([0.045 * width - float(corners[:, 0].min()) * scale[0], py - p2[1] * sy])
    return (
        origin,
        origin + p2 * scale,
        origin + tips * scale,
        origin + (xy @ camera) * scale,
        origin + corners * scale,
    )


def subspace_projection(
    ax,
    *,
    states=((1.0, 0.0, 1.2), (1.0, 0.0, -1.1)),
    transform=((1.82, 0.0, 0.0), (0.04, 1.0, 0.62), (0.0, 0.0, 1.0)),
    normal=(0.0, 0.0, 1.0),
    plane_label: str = "Subspace",
    plane_symbol: str = "$S$",
    ortho_label: str = r"$n \in S^\perp$",
    transform_label: str = "T",
    fontsize: float = 8.5,
) -> dict:
    """Draw a 3D oblique subspace projection schematic (S, S^perp, shared projection Pi_S h_1 = Pi_S h_2, and map T)."""
    h1, h2 = states
    stats = _subspace_geometry(h1, h2, transform, normal)
    w, h = ax.get_position().size * ax.figure.get_size_inches() * 72.0
    origin, p, tips, targets, slab = _subspace_view(stats, float(w), float(h))
    style.no_grid(ax, facecolor=style.THEME["face"])
    ax.set(xlim=(0.0, float(w)), ylim=(0.0, float(h)), xticks=[], yticks=[])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_edgecolor(style.THEME["edge"])
        ax.spines[sp].set_linewidth(0.75)

    def _line(points, color, lw, z, ls="-", alpha=1.0):
        ax.plot(*np.asarray(points, dtype=float).T, color=color, lw=lw, ls=ls, alpha=alpha, zorder=z)

    def _arrow(start, end, color, lw, bend=0.0, gap=0.0):
        ax.add_patch(FancyArrowPatch(
            tuple(start), tuple(end),
            arrowstyle="-|>",
            mutation_scale=10.0,
            connectionstyle=f"arc3,rad={bend}",
            shrinkA=gap,
            shrinkB=gap,
            color=color,
            lw=lw,
            ls=style.DASH_S if bend else "-",
            zorder=6,
        ))

    def _label(at, text, color=None, align="center", size=None):
        return ax.text(
            float(at[0]), float(at[1]), text,
            ha=align, va="center",
            color=style.INK if color is None else color,
            fontsize=fontsize if size is None else size,
            zorder=9,
        )

    green = style.TEAL if style.THEME.get("style") == "modern" else style.GREEN
    neutral = style.INK2

    # Lower triangle recedes behind the translucent oblique subspace slab
    ax.add_patch(Polygon([origin, p, tips[1]], fc=style.REDS[0], ec="none", alpha=0.36, zorder=1))
    _line([origin, origin - [0.0, 0.23 * h]], neutral, 0.8, 1, style.DASH_S, 0.7)
    a, b, c, d = slab
    drop = np.array([0.0, 0.021 * h])
    for p0, p1, op in ((a, b, 0.32), (b, c, 0.48)):
        ax.add_patch(Polygon([p0, p1, p1 - drop, p0 - drop], fc=green, ec=green, lw=0.45, alpha=op, zorder=2))
    ax.add_patch(Polygon(slab, fc=style.THEME["legend_face"], ec="none", alpha=0.80, zorder=2))
    ax.add_patch(Polygon(slab, fc=green, ec="none", alpha=0.095, zorder=2))
    _line([a, b, c, d, a], green, 0.8, 2, alpha=0.62)
    for u, v, count in ((b - a, d - a, 8), (d - a, b - a, 5)):
        for frac in np.arange(1, count) / count:
            _line([a + frac * u, a + frac * u + v], green, 0.4, 2, alpha=0.26)

    # Upper triangle, orthogonal normal axis, right-angle tick & shared projection vector p
    ax.add_patch(Polygon([origin, p, tips[0]], fc=style.BLUES[0], ec="none", alpha=0.43, zorder=3))
    _arrow(origin, (origin[0], h - 12.0), neutral, 1.3)
    _label((origin[0] - 7.0, h - 17.0), ortho_label, neutral, "right", fontsize + 1.2)
    _line(tips, neutral, 1.0, 4, style.DASH_S)
    p_dir = (p - origin) / max(float(np.linalg.norm(p - origin)), 1e-6)
    corner = p - 8.0 * p_dir
    _line([corner, corner + [0.0, 8.0], p + [0.0, 8.0]], green, 0.9, 5)
    _arrow(origin, p, green, 2.2, gap=4.0)
    ax.plot(*origin, **style.dot(style.INK, ms=4.8, zorder=8))
    ax.plot(*p, **style.dot(green, ms=6.2, zorder=8))

    halo = style.halo(lw=1.6, color=style.THEME["legend_face"])
    _label(origin - [7.0, 9.0], "$O$", size=fontsize).set_path_effects(halo)
    if p[1] - tips[1, 1] > 28.0 and float(np.min(np.linalg.norm(targets - p + [8.0, 10.0], axis=1))) > 10.0:
        _label(p - [8.0, 10.0], "$p$", size=fontsize + 0.4).set_path_effects(halo)

    renderer = _get_renderer(ax.figure)
    for i, (col, ink, mk) in enumerate(((style.BLUE, style.BLUES[2], "o"), (style.RED, style.REDS[2], "D"))):
        tip, target = tips[i], targets[i]
        sgn = 1.0 if i == 0 else -1.0
        _line([origin, tip], col, 1.75, 5)
        ax.plot(*tip, **style.dot(col, ms=6.2, marker=mk, zorder=8))
        _label(tip + ([0.0, 13.0] if i == 0 else [-13.0, 0.0]), rf"$h_{i + 1}$", ink, size=fontsize + 1.2)
        side = -1.0 if target[0] < p[0] - 1.0 else 1.0
        if abs(tip[1] - p[1]) > 46.0 and p[0] - origin[0] > 46.0:
            _label(p + [-11.0 * side, 0.55 * (tip[1] - p[1])], rf"$z_{i + 1}n$", size=fontsize - 0.3)
        bend = 0.10 if origin[0] + 5.0 < target[0] < p[0] - 1.0 else 0.28
        _arrow(tip, target, ink, 1.15, bend=-sgn * side * bend, gap=4.5)
        if i and not stats["separated"]:
            continue
        if min(float(np.linalg.norm(target - p)), float(np.linalg.norm(target - origin))) < 1e-8:
            continue
        _line([p, target], col, 1.05, 5, style.DOT)
        ax.plot(*target, **style.hollow_dot(col, marker=mk, ms=5.4, zorder=8))
        y_lbl = d[1] + 4.0 if i == 0 else b[1] - 10.0
        txt = _label((w - 11.0, y_lbl), rf"$\Pi_S h'_{i + 1}$", ink, "right", fontsize + 0.5)
        box = txt.get_window_extent(renderer).transformed(ax.transData.inverted())
        _line([target + [5.0, sgn * 2.0], [box.xmin - 3.0, y_lbl - sgn * 2.0]], ink, 0.7, 6)

    _label((11.0, 0.79 * h), plane_symbol, align="left", size=fontsize + 1.5)
    desc = _label((11.0, 0.72 * h), plane_label, neutral, "left", fontsize - 0.3)
    box = desc.get_window_extent(renderer).transformed(ax.transData.inverted())
    if box.xmax > origin[0] - 5.0 and " " in plane_label:
        desc.set_text(plane_label.replace(" ", "\n", 1))
        desc.set_y(0.69 * h)
        box = desc.get_window_extent(renderer).transformed(ax.transData.inverted())
    _line([[box.xmin + 0.34 * box.width, box.ymin - 3.0], a + 0.40 * (d - a)], green, 0.85, 5)

    t_sym = str(transform_label).strip("$")
    _label((w - 11.0, h - 17.0), r"$h_i = p + z_i n$", align="right", size=fontsize + 0.3)
    _label((w - 11.0, h - 34.0), rf"$h'_i = {t_sym} h_i$", align="right", size=fontsize + 0.3)
    _label((11.0, 17.0), r"$p=\Pi_S h_1=\Pi_S h_2$", align="left", size=fontsize + 0.3)
    rel = r"\ne" if stats["separated"] else "="
    if h - d[1] >= 64.0:
        _label((w - 11.0, h - 50.0), rf"$\Pi_S {t_sym} n {rel} 0$", neutral, "right", fontsize - 0.1)
    _label((w - 11.0, 17.0), rf"$\Pi_S h'_1 {rel} \Pi_S h'_2$", align="right", size=fontsize + 0.3)
    return stats


__all__ = [
    "setup_canvas",
    "stage_band",
    "flow_box",
    "flow_node",
    "flow_arrow",
    "tensor_stack",
    "manifold_contour",
    "protocol_timeline",
    "density_shift",
    "trapezoid_box",
    "mlp_icon",
    "feature_bar",
    "matrix_icon",
    "token_strip",
    "roi_frame",
    "subspace_projection",
]
