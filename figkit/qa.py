"""Dual-engine QA & accessibility auditing for research-figures.

Engine 1 (Matplotlib): text bounding-box overlap detection + WCAG 2.1 contrast audit.
Engine 2 (PyMuPDF / fitz): vector PDF audit — span overlaps, page clipping, Type 3 font
check, raster image count, effective printed font size at target venue width, and 150 DPI
print-simulation rendering.
"""
from __future__ import annotations

import os
from xml.etree import ElementTree as ET

import numpy as np
from matplotlib import colors as mcolors
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.legend import Legend
from matplotlib.patheffects import Stroke
from matplotlib.text import Text

FULL_W = 7.0
HALF_W = 3.4

# Target widths in inches (single column, full width). Check the submission template.
# Blog / web default is FULL_W (7.0 in) / HALF_W (3.4 in).
VENUE_W = {
    "neurips": (5.5, 5.5),
    "iclr": (5.5, 5.5),
    "icml": (3.25, 6.75),
    "acl": (3.03, 6.3),
    "emnlp": (3.03, 6.3),
    "aaai": (3.3, 6.975),
    "cvpr": (3.25, 6.875),
    "nature": (3.50, 7.20),
    "science": (3.35, 7.20),
}


def resolve_venue_width(venue=None, col="full") -> float:
    """Return target width in inches for a venue ('acl', 'icml', ...) and column ('single'|'full')."""
    if col not in ("single", "full"):
        raise ValueError(f"Unknown col {col!r}; expected 'single' or 'full'")
    if venue is None:
        return HALF_W if col == "single" else FULL_W
    key = venue.lower()
    if key not in VENUE_W:
        raise ValueError(f"Unknown venue {venue!r}; expected one of {tuple(VENUE_W)}")
    return VENUE_W[key][0 if col == "single" else 1]


def _relative_luminance(rgb: np.ndarray) -> float:
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def _composite(fg_rgb: np.ndarray, alpha: float, bg_rgb: np.ndarray) -> np.ndarray:
    a = float(np.clip(alpha, 0.0, 1.0))
    return a * fg_rgb + (1.0 - a) * bg_rgb


def wcag_contrast_ratio(fg, bg, bg_alpha: float = 1.0, fg_alpha: float = 1.0, base="#ffffff") -> float:
    """WCAG 2.1 contrast ratio of `fg` over `bg`, supporting alpha compositing over `base`.

    Parameters
    ----------
    fg, bg : matplotlib color spec (hex string, named color, or RGB/RGBA tuple)
    bg_alpha : float, default 1.0
        Alpha multiplier for `bg` composited onto `base` (e.g., panel face or white).
    fg_alpha : float, default 1.0
        Alpha multiplier for `fg` composited onto the effective background.
    base : matplotlib color spec, default "#ffffff"
        Opaque backdrop beneath `bg` (pass `style.THEME["face"]` for tinted panel faces).
    """
    base_rgba = mcolors.to_rgba(base)
    bg_rgba = mcolors.to_rgba(bg)
    fg_rgba = mcolors.to_rgba(fg)

    base_rgb = np.asarray(base_rgba[:3], dtype=float)
    eff_bg = _composite(np.asarray(bg_rgba[:3], dtype=float), bg_rgba[3] * bg_alpha, base_rgb)
    eff_fg = _composite(np.asarray(fg_rgba[:3], dtype=float), fg_rgba[3] * fg_alpha, eff_bg)

    l1 = _relative_luminance(eff_fg)
    l2 = _relative_luminance(eff_bg)
    # Compare unrounded values: 4.499 is below a 4.5 threshold.
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


def _legend_text_map(fig) -> dict[int, Legend]:
    """Map id(Text) -> owning Legend for every legend on the figure."""
    owners: dict[int, Legend] = {}
    for leg in fig.findobj(Legend):
        for t in leg.get_texts():
            owners[id(t)] = leg
        title = leg.get_title()
        if title is not None:
            owners[id(title)] = leg
    return owners


def _text_stroke_color(text_artist: Text):
    """Return stroke foreground color if the Text has a Stroke PathEffect (e.g., halo())."""
    effects = text_artist.get_path_effects() or []
    for eff in effects:
        if isinstance(eff, Stroke):
            gc = getattr(eff, "_gc", {}) or {}
            fg = gc.get("foreground")
            if fg is not None:
                return fg
    return None


def _inactive_tick_label_ids(fig) -> set[int]:
    """Return id(Text) for Tick labels that Matplotlib skips during Axis.draw().

    Matplotlib's LogLocator (and cached majorTicks/minorTicks pools) can retain Tick
    objects whose location lies outside `axis.get_view_interval()` or whose label1On /
    label2On flag is False while `label.get_visible()` remains True.
    Also handles `mplot3d` 3D axes (`xaxis`, `yaxis`, `zaxis`) cleanly.
    """
    inactive: set[int] = set()
    for ax in fig.axes:
        ax_vis = ax.get_visible()
        axes_objs = (ax.xaxis, ax.yaxis, ax.zaxis) if getattr(ax, "name", None) == "3d" else (ax.xaxis, ax.yaxis)
        for axis_obj in axes_objs:
            axis_vis = ax_vis and ax.axison and axis_obj.get_visible()
            try:
                v0, v1 = axis_obj.get_view_interval()
                lo, hi = (float(v0), float(v1)) if v0 <= v1 else (float(v1), float(v0))
            except Exception:
                lo, hi = -np.inf, np.inf
            span = abs(hi - lo) if np.isfinite(lo) and np.isfinite(hi) else 1.0
            tol = max(1e-12, 1e-9 * max(span, abs(lo) if np.isfinite(lo) else 1.0, abs(hi) if np.isfinite(hi) else 1.0, 1.0))
            ticks = list(getattr(axis_obj, "majorTicks", []))
            if not ticks:
                try:
                    ticks = list(axis_obj.get_major_ticks())
                except Exception:
                    ticks = []
            minor_ticks = list(getattr(axis_obj, "minorTicks", []))
            if not minor_ticks:
                try:
                    minor_ticks = list(axis_obj.get_minor_ticks())
                except Exception:
                    minor_ticks = []
            ticks.extend(minor_ticks)
            for tk in ticks:
                try:
                    loc = float(tk.get_loc())
                except Exception:
                    loc = float("nan")
                in_view = (
                    axis_vis
                    and tk.get_visible()
                    and np.isfinite(loc)
                    and (lo - tol <= loc <= hi + tol)
                )
                if hasattr(tk, "label1") and (not in_view or not getattr(tk, "label1On", True)):
                    inactive.add(id(tk.label1))
                if hasattr(tk, "label2") and (not in_view or not getattr(tk, "label2On", True)):
                    inactive.add(id(tk.label2))
            if not axis_vis:
                if hasattr(axis_obj, "label"):
                    inactive.add(id(axis_obj.label))
                if hasattr(axis_obj, "offsetText"):
                    inactive.add(id(axis_obj.offsetText))
    return inactive


def _visible_text_items(fig, renderer=None):
    """Yield (text_artist, window_bbox_px, owning_legend_or_None) for visible on-canvas texts."""
    fig_w_px, fig_h_px = fig.bbox.size
    if renderer is None:
        renderer = RendererAgg(fig_w_px, fig_h_px, fig.dpi)
        fig.draw(renderer)
    leg_owners = _legend_text_map(fig)
    inactive_ticks = _inactive_tick_label_ids(fig)

    for t in fig.findobj(Text):
        if id(t) in inactive_ticks:
            continue
        if not t.get_visible() or not t.get_text().strip():
            continue
        leg = leg_owners.get(id(t))
        if (leg is not None and not leg.get_visible()) or (t.axes is not None and not t.axes.get_visible()):
            continue
        if mcolors.to_rgba(t.get_color(), t.get_alpha())[3] <= 0:
            continue
        try:
            box = t.get_window_extent(renderer)
        except Exception:
            continue
        if not np.all(np.isfinite(box.get_points())):
            continue
        if box.width <= 0 or box.height <= 0:
            continue
        if t.get_clip_on():
            clip_box = t.get_clip_box()
            if clip_box is not None:
                x0 = max(box.x0, clip_box.x0)
                y0 = max(box.y0, clip_box.y0)
                x1 = min(box.x1, clip_box.x1)
                y1 = min(box.y1, clip_box.y1)
                if x1 <= x0 or y1 <= y0:
                    continue
        if box.x1 < 0 or box.y1 < 0 or box.x0 > fig_w_px or box.y0 > fig_h_px:
            continue
        yield t, box, leg


def mpl_text_overlaps(fig, min_pt: float = 1.0) -> list[tuple[str, str, float, float]]:
    """Detect overlapping visible Matplotlib Text artists (in points).

    Uses a tight glyph-core vertical inset (12% top/bottom) and handles intra-legend
    line spacing cleanly so tight mathtext legends do not trigger false positives while
    genuine annotation/label/legend collisions are caught.
    """
    return _overlaps(_visible_text_items(fig), fig.dpi, min_pt)


def _overlaps(text_items, dpi, min_pt=1.0):
    items = []
    for t, box, leg in text_items:
        h = box.height
        pad_y = 0.12 * h
        core = (box.x0, box.y0 + pad_y, box.x1, box.y1 - pad_y)
        items.append((t.get_text().replace("\n", " ")[:36], core, id(leg) if leg is not None else None))

    px_per_pt = dpi / 72.0
    overlaps = []
    for i in range(len(items)):
        a_txt, (ax0, ay0, ax1, ay1), leg_a = items[i]
        for j in range(i + 1, len(items)):
            b_txt, (bx0, by0, bx1, by1), leg_b = items[j]
            ox = (min(ax1, bx1) - max(ax0, bx0)) / px_per_pt
            oy = (min(ay1, by1) - max(ay0, by0)) / px_per_pt
            if ox <= min_pt or oy <= min_pt:
                continue
            if leg_a is not None and leg_a == leg_b:
                min_h_pt = min(ay1 - ay0, by1 - by0) / px_per_pt
                if oy < max(min_pt, 0.35 * min_h_pt):
                    continue
            overlaps.append((a_txt, b_txt, round(float(ox), 1), round(float(oy), 1)))
    return overlaps


class _BackgroundRenderer(RendererAgg):
    """Render the fills, grids, text boxes and legends without their glyphs."""

    def draw_text(self, *args, **kwargs):
        pass

    draw_tex = draw_text


def _background_color(pixels, box):
    # Sample the central half of the label. A median reduces grid-line aliasing.
    h, w = pixels.shape[:2]
    x = (box.x0 + box.x1) / 2
    y = h - (box.y0 + box.y1) / 2
    dx, dy = box.width / 4, box.height / 4
    x0, x1 = np.clip([int(x - dx), int(x + dx)], 0, w - 1)
    y0, y1 = np.clip([int(y - dy), int(y + dy)], 0, h - 1)
    rgba = pixels[y0:y1 + 1, x0:x1 + 1].astype(float) / 255
    return np.median(rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:]), axis=(0, 1))


def check_wcag_texts(fig, min_ratio: float = 4.5, large_min_ratio: float = 3.0) -> dict:
    """Estimate contrast against a text-free rendering of bars, meshes, frames and fills.

    Review varied backgrounds by eye. The sample represents the center of each label.
    """
    renderer = _BackgroundRenderer(*fig.bbox.size, fig.dpi)
    fig.draw(renderer)
    pixels = np.asarray(renderer.buffer_rgba())
    ratios = []
    violations = []

    for t, box, _ in _visible_text_items(fig, renderer):
        # Matplotlib overrides a color's alpha when a separate artist alpha is set.
        fg = mcolors.to_rgba(t.get_color(), t.get_alpha())
        bg = _background_color(pixels, box)
        stroke = _text_stroke_color(t)
        ratio = wcag_contrast_ratio(fg, bg if stroke is None else stroke, base=bg)
        ratios.append(ratio)

        fs = float(t.get_fontsize())
        weight = str(t.get_fontweight()).lower()
        is_large = fs >= 18.0 or (fs >= 14.0 and weight in ("bold", "heavy", "black", "700", "800", "900"))
        req = min(large_min_ratio, min_ratio) if is_large else min_ratio
        if ratio < req:
            violations.append(dict(
                text=t.get_text().replace("\n", " ")[:36],
                ratio=round(ratio, 4),
                required=req,
                fontsize=round(fs, 2),
            ))

    return dict(
        wcag_checked=True,
        wcag_min_ratio_required=min_ratio,
        wcag_min_contrast=round(min(ratios), 4) if ratios else None,
        wcag_violations=violations[:20],
        wcag_violation_count=len(violations),
    )


def _rect_gap(a, b) -> tuple[float, float]:
    dx = max(0.0, max(a.x0 - b.x1, b.x0 - a.x1))
    dy = max(0.0, max(a.y0 - b.y1, b.y0 - a.y1))
    return dx, dy


def _is_math_script(span: dict, all_spans: list[dict], idx: int) -> bool:
    """Detect whether a small PDF span is a mathtext subscript/superscript of an adjacent base."""
    s_size = span["size"]
    s_box = span["bbox"]
    for j, other in enumerate(all_spans):
        if j == idx or span["key"][0] != other["key"][0]:
            continue
        o_size = other["size"]
        # Scripts are ~70% of the base. A small label next to a larger label
        # must still count when checking the printed font floor.
        if not 0.62 * o_size <= s_size <= 0.78 * o_size:
            continue
        dx, dy = _rect_gap(s_box, other["bbox"])
        if span["key"] == other["key"] or max(dx, dy) <= 0.25 * o_size:
            return True
    return False


def pdf_audit(
    pdf_path: str,
    min_pt: float = 6.3,
    venue=None,
    col: str = "full",
    allow_raster: bool = False,
) -> dict:
    """Audit a rendered vector PDF using PyMuPDF (fitz)."""
    try:
        import fitz
    except ImportError:
        return dict(pdf_audit="skipped (PyMuPDF not installed)")

    target_w_in = resolve_venue_width(venue=venue, col=col)
    if venue is None and col == "full":
        target_w_in = None  # Audit the native page width by default.

    with fitz.open(pdf_path) as doc:
        if not doc.is_pdf or len(doc) != 1:
            raise ValueError("Expected a single-page figure PDF")
        page = doc[0]
        W, H = float(page.rect.width), float(page.rect.height)
        n_img = len(page.get_images())
        raw_fonts = page.get_fonts()
        font_names = sorted({f[3] for f in raw_fonts})
        type3 = [f for f in raw_fonts if f[2] == "Type3"]

        flags = fitz.TEXTFLAGS_DICT | getattr(fitz, "TEXT_ACCURATE_BBOXES", 0)
        # Include off-page text. The default extraction silently drops clipped glyphs.
        flags &= ~(fitz.TEXT_PRESERVE_IMAGES | getattr(fitz, "TEXT_MEDIABOX_CLIP", 0))
        d = page.get_text("dict", flags=flags, clip=fitz.INFINITE_RECT())
        spans = []
        for bi, blk in enumerate(d["blocks"]):
            for li, ln in enumerate(blk.get("lines", [])):
                for sp in ln["spans"]:
                    if sp["text"].strip():
                        spans.append(dict(
                            text=sp["text"],
                            size=float(sp["size"]),
                            font=sp["font"],
                            bbox=fitz.Rect(sp["bbox"]),
                            key=(bi, li),
                        ))

        clipped = [
            s["text"] for s in spans
            if s["bbox"].x0 < -0.5 or s["bbox"].y0 < -0.5
            or s["bbox"].x1 > W + 0.5 or s["bbox"].y1 > H + 0.5
        ]

        scale = (target_w_in * 72.0) / W if target_w_in is not None else 1.0

        is_script = [_is_math_script(s, spans, i) for i, s in enumerate(spans)]
        sizes = [round(s["size"], 2) for s in spans]
        nonsub_spans = [s for s, sc in zip(spans, is_script) if not sc]
        min_nonsub = min((s["size"] for s in nonsub_spans), default=None)
        min_printed = round(min_nonsub * scale, 2) if min_nonsub is not None else None
        small_text = [
            (s["text"][:24], round(s["size"] * scale, 2), s["font"])
            for s in nonsub_spans
            if s["size"] * scale < min_pt - 0.05
        ]

        def core(r):
            h = r.height
            w = r.width
            px = min(0.15, 0.1 * w)
            py = min(0.12 * h, max(0.0, 0.5 * h - 0.1))
            return fitz.Rect(r.x0 + px, r.y0 + py, r.x1 - px, r.y1 - py)

        cores = [core(s["bbox"]) for s in spans]
        pdf_ov = []
        for i in range(len(spans)):
            for j in range(i + 1, len(spans)):
                if spans[i]["key"] == spans[j]["key"]:
                    continue
                # Skip a math sub/superscript brushing its immediate parent glyph
                if is_script[i] or is_script[j]:
                    a0, b0 = spans[i]["bbox"], spans[j]["bbox"]
                    larger = max(spans[i]["size"], spans[j]["size"])
                    smaller = min(spans[i]["size"], spans[j]["size"])
                    if larger >= smaller / 0.78:
                        dx, dy = _rect_gap(a0, b0)
                        if dx <= 0.5 * larger and dy <= 0.5 * larger:
                            continue
                a, b = cores[i], cores[j]
                ox = min(a.x1, b.x1) - max(a.x0, b.x0)
                oy = min(a.y1, b.y1) - max(a.y0, b.y0)
                if ox > 0.6 and oy > 0.6:
                    pdf_ov.append((spans[i]["text"][:24], spans[j]["text"][:24], round(ox, 1), round(oy, 1)))

        return dict(
            page_pt=[round(W, 2), round(H, 2)],
            venue_scale=round(scale, 3),
            raster_images=n_img,
            allow_raster=bool(allow_raster),
            type3_fonts=len(type3),
            fonts=font_names,
            pdf_text_spans=len(spans),
            clipped_words=len(clipped),
            clipped_details=clipped[:20],
            pdf_span_overlaps=len(pdf_ov),
            pdf_overlap_details=pdf_ov[:20],
            min_text_pt=min(sizes) if sizes else None,
            min_nonsub_pt=round(min_nonsub, 2) if min_nonsub is not None else None,
            min_printed_pt=min_printed,
            small_text=small_text[:20],
            math_subscripts=sum(is_script),
        )


def render_print_sim(pdf_path: str, out_path: str | None = None, venue=None, col: str = "full", dpi: int = 150) -> str:
    """Render a 150 DPI print-size PNG simulation of `pdf_path` scaled to target venue width."""
    import fitz

    target_w_in = resolve_venue_width(venue=venue, col=col)
    target_px = target_w_in * float(dpi)
    if out_path is None:
        stem, _ = os.path.splitext(pdf_path)
        tag = venue.lower() if venue is not None else col
        out_path = f"{stem}_{tag}_print.png"

    with fitz.open(pdf_path) as doc:
        pg = doc[0]
        zoom = target_px / float(pg.rect.width)
        pix = pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        pix.save(out_path)
    return out_path


def _svg_audit(path):
    """Inspect native text, Matplotlib outline groups and embedded raster images."""
    root = ET.parse(path).getroot()
    ns = "{http://www.w3.org/2000/svg}" if root.tag.startswith("{") else ""
    if root.tag != ns + "svg":
        raise ValueError("Root element is not SVG")
    text_tag = ns + "text"
    n_text = sum(1 for t in root.iter(text_tag) if "".join(t.itertext()).strip())
    n_images = sum(1 for _ in root.iter(ns + "image"))
    outlines = [
        g.get("id") for g in root.iter(ns + "g")
        if g.get("id", "").startswith("text_") and g.find(".//" + text_tag) is None
        and (g.find(".//" + ns + "path") is not None or g.find(".//" + ns + "use") is not None)
    ]
    return dict(svg_valid=True, svg_text_elements=n_text, svg_raster_images=n_images,
                svg_outlined_text=len(outlines), svg_outlined_groups=outlines[:20])


def audit_figure(
    fig,
    pdf_path: str | None = None,
    min_pt: float = 6.3,
    venue=None,
    col: str = "full",
    check_wcag: bool | float = False,
    allow_raster: bool = False,
    strict: bool = False,
    svg_path: str | None = None,
    theme_name: str | None = None,
) -> dict:
    """Run dual-engine automated figure QA (Matplotlib + PyMuPDF PDF + optional WCAG & SVG).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    pdf_path : str or None
        Path to saved PDF for vector/font/clipping/span-overlap audit.
    min_pt : float, default 6.3
        Minimum effective printed font size (pt) for non-subscript text.
    venue : str or None
        Optional venue key in VENUE_W ('acl', 'icml', 'neurips', 'iclr', 'emnlp', 'aaai', 'cvpr', 'nature', 'science').
    col : {'full', 'single'}, default 'full'
        Target column span when `venue` is specified.
    check_wcag : bool or float, default False
        If True, audits all visible texts at WCAG AA (4.5:1 normal, 3.0:1 large) and gates PASS.
        If a float (e.g. 3.0 or 4.5), uses that ratio as the normal-text threshold and gates PASS.
    allow_raster : bool, default False
        If False, embedded images in PDF/SVG fail QA. Set True for intentional imshow/photos.
    strict : bool, default False
        If True, raises AssertionError when QA fails.
    svg_path : str or None
        Optional saved SVG path to verify root, editable text and image elements.
    theme_name : str or None
        Optional theme label to record in the report.
    """
    text_items = list(_visible_text_items(fig))
    mpl_ov = _overlaps(text_items, fig.dpi)
    issues: list[str] = []
    if mpl_ov:
        issues.append(f"{len(mpl_ov)} Matplotlib text overlap(s)")

    report: dict = dict(
        theme=theme_name or "custom",
        mpl_text_count=len(text_items),
        pdf_checked=False,
        svg_checked=False,
        mpl_text_overlaps=len(mpl_ov),
        mpl_overlap_details=mpl_ov[:20],
    )

    if check_wcag is not False:
        req_ratio = 4.5 if check_wcag is True else float(check_wcag)
        wcag_rep = check_wcag_texts(fig, min_ratio=req_ratio)
        report.update(wcag_rep)
        if wcag_rep["wcag_violation_count"] > 0:
            issues.append(
                f"{wcag_rep['wcag_violation_count']} WCAG contrast violation(s) (<{req_ratio:.1f}:1)"
            )
    else:
        report["wcag_checked"] = False

    if svg_path is not None:
        try:
            report.update(_svg_audit(svg_path))
            report["svg_checked"] = True
            if text_items and not report["svg_text_elements"]:
                issues.append("No editable text found in SVG")
            if report["svg_outlined_text"]:
                issues.append(f"{report['svg_outlined_text']} outlined text group(s) in SVG")
            if not allow_raster and report["svg_raster_images"]:
                issues.append(f"{report['svg_raster_images']} raster image(s) in SVG")
        except (ET.ParseError, OSError, ValueError) as exc:
            report["svg_valid"] = False
            issues.append(f"Cannot audit SVG: {exc}")

    if pdf_path is not None:
        try:
            pdf_rep = pdf_audit(pdf_path, min_pt=min_pt, venue=venue, col=col, allow_raster=allow_raster)
        except (OSError, RuntimeError, ValueError) as exc:
            pdf_rep = {"pdf_audit": str(exc)}
        report.update(pdf_rep)
        if "pdf_audit" in pdf_rep:
            issues.append(f"Cannot audit PDF: {pdf_rep['pdf_audit']}")
        else:
            report["pdf_checked"] = True
            if text_items and not pdf_rep["pdf_text_spans"]:
                issues.append("No extractable text found in PDF")
            if not allow_raster and pdf_rep["raster_images"] > 0:
                issues.append(f"{pdf_rep['raster_images']} raster image(s) in PDF")
            if pdf_rep["type3_fonts"] > 0:
                issues.append(f"{pdf_rep['type3_fonts']} Type 3 font(s) in PDF")
            if pdf_rep["clipped_words"] > 0:
                issues.append(f"{pdf_rep['clipped_words']} clipped text span(s) in PDF")
            if pdf_rep["pdf_span_overlaps"] > 0:
                issues.append(f"{pdf_rep['pdf_span_overlaps']} PDF span overlap(s)")
            if pdf_rep["small_text"]:
                issues.append(
                    f"min printed font {pdf_rep['min_printed_pt']} pt < {min_pt} pt"
                )

    report["issues"] = issues
    report["PASS"] = len(issues) == 0

    if strict and not report["PASS"]:
        raise AssertionError(f"Figure QA failed: {'; '.join(issues)}")
    return report
