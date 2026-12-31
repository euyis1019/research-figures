"""research-figures house style (matplotlib, v0.7).

Core: apply, palette, venue_width, figsize, tint_cmap, diverging_cmap, align_xlabels,
no_grid, save, check_row, audit_figure.
Helpers: bb, infobox, dot, hollow_dot, halo, repel, shade_interp, label_values,
outer_labels_only, bottom_legend, add_ref_band, group_brackets, break_marks,
r_half, fmt_num, fmt_pct, contrast_text, wcag_contrast_ratio.

Style Families x Background Palettes (2 x 3 = 6 presets):
  - style="classic" (default): crisp 4-side editorial box + classic saturated hues
      * classic / warm  (default): warm tinted panel (#eee7dd), white grid, full black box
      * classic / cool:            cool tinted panel (#eaeaf2), white grid, full black box
      * classic / white:           pure white panel (#ffffff), crisp #222222 box, vibrant blue/red
  - style="modern": open top/right Tufte spines + Brewing low-glare academic palette
      * modern / white:            pure white panel (#ffffff), slate-navy ink, low-glare Brewing hues
      * modern / warm:             refined warm paper (#f7f3ec), open spines, Brewing hues
      * modern / cool:             refined cool slate (#f1f5f9), open spines, Brewing hues

Shorthand themes "classic_warm", "classic_cool", "classic_white", "modern_warm",
"modern_cool", "modern_white" are also accepted by apply().

Fonts:
  - "cm"    (default): Computer Modern (cmr10 + STIXGeneral, mathtext.fontset="cm")
  - "times":           Times New Roman (+ Liberation/DejaVu Serif fallback, mathtext.fontset="stix")
"""
from __future__ import annotations

from contextlib import ExitStack
from copy import copy
from decimal import Decimal, ROUND_HALF_UP
from io import StringIO
import os
from pathlib import Path
import re
import warnings
from xml.sax.saxutils import quoteattr

import matplotlib as mpl
from matplotlib import font_manager
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgba
from matplotlib.text import Text
import numpy as np

if __package__:
    from . import qa as _qa
else:
    import qa as _qa

# Re-export QA primitives & venue constants so both `figkit.style` and `figkit.qa` expose them
FULL_W = _qa.FULL_W
HALF_W = _qa.HALF_W
VENUE_W = _qa.VENUE_W
wcag_contrast_ratio = _qa.wcag_contrast_ratio
mpl_text_overlaps = _qa.mpl_text_overlaps
check_wcag_texts = _qa.check_wcag_texts
pdf_audit = _qa.pdf_audit
render_print_sim = _qa.render_print_sim

# --------------------------------------------------------- theme palettes ----
_EDITORIAL_PALETTE = dict(
    REDS=["#f5957f", "#d83611", "#711c09"],     # baseline / failure / before / early
    BLUES=["#91b4ee", "#3879e0", "#154084"],    # method / gain / after / late
    RED="#d83611",
    BLUE="#3879e0",
    RED_ALERT="#b23a3a",
    ORANGE="#ed9455",
    GREEN="#2e8b57",
    TEAL="#1f8a80",
    PURPLE="#7a5ca8",
    GOLD="#c48a1d",
    SLATE="#6f7782",
    INK="#262626",
    NAVY="#1d2a3a",
    INK2="#5a5650",
    GRAY="#8c8780",
    MID="#8c8780",
    LIGHT="#d4cdc2",
    GRID="white",
    TRACK="#e6dfd4",
    ROW_ALT="#f4f0ea",
    ROW_SUM="#e6dfd4",
    BAND1="#dcd0ea",
    BAND2="#b5ded8",
    PALE_BLUE="#dce7fa",
    PALE_ORANGE="#fae3dd",
    PALE_TEAL="#d6eeea",
    PALE_PURPLE="#ece5f5",
    PALE_GOLD="#fbf3df",
    BLUE_DEEP="#154084",
    ORANGE_DEEP="#711c09",
    TEAL_DEEP="#0f5c54",
    PURPLE_DEEP="#4e3170",
    GOLD_DEEP="#7a5209",
    SLATE_DARK="#3f4650",
    CYCLE=["#3879e0", "#d83611", "#1f8a80", "#7a5ca8", "#c48a1d", "#6f7782"],
)

_COOL_PALETTE = {
    **_EDITORIAL_PALETTE,
    "LIGHT": "#cccce0",
    "TRACK": "#e2e2ee",
    "ROW_ALT": "#f4f4f8",
    "ROW_SUM": "#e2e2ee",
}

_CLASSIC_WHITE_PALETTE = {
    **_EDITORIAL_PALETTE,
    "BLUES": ["#91b4ee", "#2466d6", "#154084"],
    "BLUE": "#2466d6",
    "LIGHT": "#cbd5e1",
    "GRID": "#dce4ee",
    "TRACK": "#e8eef5",
    "ROW_ALT": "#f3f6fa",
    "ROW_SUM": "#e5ecf4",
    "CYCLE": ["#2466d6", "#d83611", "#1f8a80", "#7a5ca8", "#c48a1d", "#6f7782"],
}

# Brewing top-venue low-glare academic palette (modern style family)
_MODERN_WHITE_PALETTE = dict(
    REDS=["#E69B79", "#B64C20", "#7A280A"],     # warm rust / contrast accent ramp
    BLUES=["#8BB4DC", "#215D9C", "#13365C"],    # deep academic blue ramp
    RED="#B64C20",                              # primary contrast accent
    BLUE="#215D9C",                             # primary method accent
    RED_ALERT="#B23A3A",                        # error / loss highlight
    ORANGE="#B64C20",
    GREEN="#2E7D4F",
    TEAL="#03776F",
    PURPLE="#7852A0",
    GOLD="#C08A1E",
    SLATE="#6D7F91",
    INK="#172E45",
    NAVY="#193657",
    INK2="#52677C",
    GRAY="#7490A9",
    MID="#7490A9",
    LIGHT="#BFCFDD",
    GRID="#E3EBF2",
    TRACK="#E9EEF3",
    ROW_ALT="#EDF2F7",
    ROW_SUM="#E2EAF3",
    BAND1="#D3C5E6",
    BAND2="#9FD6CB",
    PALE_BLUE="#DCE8F5",
    PALE_ORANGE="#F7E3D8",
    PALE_TEAL="#D6EEEA",
    PALE_PURPLE="#ECE5F5",
    PALE_GOLD="#FBF3DF",
    BLUE_DEEP="#13365C",
    ORANGE_DEEP="#7A280A",
    TEAL_DEEP="#02524C",
    PURPLE_DEEP="#4E3170",
    GOLD_DEEP="#78530A",
    SLATE_DARK="#3B4F63",
    CYCLE=["#215D9C", "#B64C20", "#03776F", "#7852A0", "#C08A1E", "#6D7F91"],
)
_WHITE_PALETTE = _MODERN_WHITE_PALETTE

_MODERN_WARM_PALETTE = {
    **_MODERN_WHITE_PALETTE,
    "LIGHT": "#d3c9b8",
    "GRID": "#e6dfd3",
    "TRACK": "#eae3d7",
    "ROW_ALT": "#eee8dc",
    "ROW_SUM": "#e5ddd0",
}

_MODERN_COOL_PALETTE = {
    **_MODERN_WHITE_PALETTE,
    "GRID": "#dde6ef",
    "TRACK": "#e4ebf3",
    "ROW_ALT": "#e6eef6",
    "ROW_SUM": "#dce6f1",
}

STYLES = ("classic", "modern")

_STYLE_PALETTES = {
    ("classic", "warm"): _EDITORIAL_PALETTE,
    ("classic", "cool"): _COOL_PALETTE,
    ("classic", "white"): _CLASSIC_WHITE_PALETTE,
    ("modern", "white"): _MODERN_WHITE_PALETTE,
    ("modern", "warm"): _MODERN_WARM_PALETTE,
    ("modern", "cool"): _MODERN_COOL_PALETTE,
}

_THEME_PALETTES = {
    "warm": _EDITORIAL_PALETTE,
    "cool": _COOL_PALETTE,
    "white": _CLASSIC_WHITE_PALETTE,
}

# Live module-level color tokens (mutated/updated automatically on every apply())
REDS = list(_EDITORIAL_PALETTE["REDS"])
BLUES = list(_EDITORIAL_PALETTE["BLUES"])
CYCLE = list(_EDITORIAL_PALETTE["CYCLE"])
RED = _EDITORIAL_PALETTE["RED"]
BLUE = _EDITORIAL_PALETTE["BLUE"]
RED_ALERT = _EDITORIAL_PALETTE["RED_ALERT"]
ORANGE = _EDITORIAL_PALETTE["ORANGE"]
GREEN = _EDITORIAL_PALETTE["GREEN"]
TEAL = _EDITORIAL_PALETTE["TEAL"]
PURPLE = _EDITORIAL_PALETTE["PURPLE"]
GOLD = _EDITORIAL_PALETTE["GOLD"]
SLATE = _EDITORIAL_PALETTE["SLATE"]
INK = _EDITORIAL_PALETTE["INK"]
NAVY = _EDITORIAL_PALETTE["NAVY"]
INK2 = _EDITORIAL_PALETTE["INK2"]
GRAY = _EDITORIAL_PALETTE["GRAY"]
MID = _EDITORIAL_PALETTE["MID"]
LIGHT = _EDITORIAL_PALETTE["LIGHT"]
GRID = _EDITORIAL_PALETTE["GRID"]
TRACK = _EDITORIAL_PALETTE["TRACK"]
ROW_ALT = _EDITORIAL_PALETTE["ROW_ALT"]
ROW_SUM = _EDITORIAL_PALETTE["ROW_SUM"]
BAND1 = _EDITORIAL_PALETTE["BAND1"]
BAND2 = _EDITORIAL_PALETTE["BAND2"]
PALE_BLUE = _EDITORIAL_PALETTE["PALE_BLUE"]
PALE_ORANGE = _EDITORIAL_PALETTE["PALE_ORANGE"]
PALE_TEAL = _EDITORIAL_PALETTE["PALE_TEAL"]
PALE_PURPLE = _EDITORIAL_PALETTE["PALE_PURPLE"]
PALE_GOLD = _EDITORIAL_PALETTE["PALE_GOLD"]
BLUE_DEEP = _EDITORIAL_PALETTE["BLUE_DEEP"]
ORANGE_DEEP = _EDITORIAL_PALETTE["ORANGE_DEEP"]
TEAL_DEEP = _EDITORIAL_PALETTE["TEAL_DEEP"]
PURPLE_DEEP = _EDITORIAL_PALETTE["PURPLE_DEEP"]
GOLD_DEEP = _EDITORIAL_PALETTE["GOLD_DEEP"]
SLATE_DARK = _EDITORIAL_PALETTE["SLATE_DARK"]

_STYLE_THEMES = {
    ("classic", "warm"): dict(
        style="classic",
        name="warm",
        face="#eee7dd",
        dark="#b3a58f",
        grid="white",
        edge="black",
        band="white",
        region_alt="#f4f0ea",
        row_alt="#f4f0ea",
        row_sum="#e6dfd4",
        contour_line="white",
        legend_face="#f4f0ea",
        legend_edge="#cccccc",
        landscape_stops=["#f4f0ea", "#eee7dd", "#b3a58f", "#8c8780"],
        valley_fill="#f4f0ea",
        spines_top_right=True,
    ),
    ("classic", "cool"): dict(
        style="classic",
        name="cool",
        face="#eaeaf2",
        dark="#a3a3b8",
        grid="white",
        edge="black",
        band="white",
        region_alt="#f4f4f8",
        row_alt="#f4f4f8",
        row_sum="#e2e2ee",
        contour_line="white",
        legend_face="#f4f4f8",
        legend_edge="#cccccc",
        landscape_stops=["#f4f4f8", "#eaeaf2", "#a3a3b8", "#8c8780"],
        valley_fill="#f4f4f8",
        spines_top_right=True,
    ),
    ("classic", "white"): dict(
        style="classic",
        name="white",
        face="#ffffff",
        dark="#b8c4d0",
        tint_start="#f4f7fb",
        tint_end="#2466d6",
        grid="#dce4ee",
        edge="#222222",
        band="#edf2f7",
        region_alt="#f3f6fa",
        row_alt="#f3f6fa",
        row_sum="#e5ecf4",
        contour_line="#ffffff",
        legend_face="#ffffff",
        legend_edge="#cbd5e1",
        landscape_stops=["#f7f9fc", "#dde5ef", "#9fb0c4", "#6b7888"],
        valley_fill="#eef3f8",
        spines_top_right=True,
    ),
    ("modern", "white"): dict(
        style="modern",
        name="white",
        face="#ffffff",
        dark="#7490a9",
        tint_start="#f3f7fa",
        tint_end="#215d9c",
        grid="#e3ebf2",
        edge="#7490a9",
        band="#edf2f7",
        region_alt="#f3f6fa",
        row_alt="#edf2f7",
        row_sum="#e2eaf3",
        contour_line="#ffffff",
        legend_face="#ffffff",
        legend_edge="#bfcfdd",
        landscape_stops=["#f7fafc", "#dce7f0", "#95aec5", "#4c6782"],
        valley_fill="#edf3f8",
        spines_top_right=False,
    ),
    ("modern", "warm"): dict(
        style="modern",
        name="warm",
        face="#f7f3ec",
        dark="#8c8070",
        tint_start="#f7f3ec",
        tint_end="#215d9c",
        grid="#e6dfd3",
        edge="#8c8070",
        band="#efe8dc",
        region_alt="#f0eae0",
        row_alt="#eee8dc",
        row_sum="#e5ddd0",
        contour_line="#ffffff",
        legend_face="#fbf8f3",
        legend_edge="#d3c9b8",
        landscape_stops=["#faf7f2", "#eae1d2", "#b3a38c", "#6c6154"],
        valley_fill="#f1ebe0",
        spines_top_right=False,
    ),
    ("modern", "cool"): dict(
        style="modern",
        name="cool",
        face="#f1f5f9",
        dark="#7490a9",
        tint_start="#f1f5f9",
        tint_end="#215d9c",
        grid="#dde6ef",
        edge="#7490a9",
        band="#e6edf5",
        region_alt="#e9f0f7",
        row_alt="#e6eef6",
        row_sum="#dce6f1",
        contour_line="#ffffff",
        legend_face="#f8fafc",
        legend_edge="#bfcfdd",
        landscape_stops=["#f8fafc", "#dfe8f2", "#91aac2", "#4b647d"],
        valley_fill="#e7eef6",
        spines_top_right=False,
    ),
}

THEMES = {
    "warm": _STYLE_THEMES[("classic", "warm")],
    "cool": _STYLE_THEMES[("classic", "cool")],
    "white": _STYLE_THEMES[("classic", "white")],
}
STYLE = "classic"
THEME = THEMES["warm"].copy()
VENUE = None
FONT = "cm"

DASH = (0, (4, 2.5))     # reference / chord line
DASH_S = (0, (3, 2))     # event markers, baselines
DOT = (0, (1, 1.5))      # secondary analytic term

_DEFAULT_FIGSIZE = list(mpl.rcParams["figure.figsize"])
_FLOAT_FMT_RE = re.compile(r"^\{:(\+)?\.(\d+)f\}(.*)$")
_TIMES_REGISTERED = False


def _sync_palette(style_name: str, theme_name: str) -> None:
    """Update module-level palette globals AND in-place list tokens for `(style_name, theme_name)`."""
    pal = _STYLE_PALETTES[(style_name, theme_name)]
    REDS[:] = pal["REDS"]
    BLUES[:] = pal["BLUES"]
    CYCLE[:] = pal["CYCLE"]
    g = globals()
    for key, val in pal.items():
        if key not in ("REDS", "BLUES", "CYCLE"):
            g[key] = val


def _resolve_times_family() -> list[str]:
    """Register Windows Times New Roman fonts if present, with graceful cross-platform fallback."""
    global _TIMES_REGISTERED
    if not _TIMES_REGISTERED:
        font_dir = Path("C:/Windows/Fonts")
        if font_dir.is_dir():
            for fname in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
                fp = font_dir / fname
                if fp.exists():
                    try:
                        font_manager.fontManager.addfont(str(fp))
                    except Exception:
                        pass
        _TIMES_REGISTERED = True

    for candidate in ("Times New Roman", "Liberation Serif", "DejaVu Serif"):
        try:
            font_manager.findfont(candidate, fallback_to_default=False)
            return [candidate, "STIXGeneral", "DejaVu Serif", "serif"]
        except ValueError:
            continue
    return ["STIXGeneral", "DejaVu Serif", "serif"]


def palette() -> dict:
    """Return a fresh dict of all active color tokens for the current `(style, theme)` preset."""
    t_name = THEME.get("name", "warm")
    s_name = THEME.get("style", STYLE)
    pal = _STYLE_PALETTES[(s_name, t_name)]
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in pal.items()}
    out.update(style=s_name, theme=t_name, font=FONT, venue=VENUE)
    return out


def _resolve_style_theme(theme: str, style_name: str | None) -> tuple[str, str]:
    raw = str(theme).strip().lower()
    if "_" in raw:
        parts = raw.split("_", 1)
        if parts[0] in STYLES and parts[1] in THEMES:
            if style_name is not None and style_name.lower() != parts[0]:
                raise ValueError(
                    f"Conflicting style {style_name!r} and shorthand theme {theme!r}"
                )
            return parts[0], parts[1]
        raise ValueError(
            f"Unknown theme {theme!r}; expected one of {tuple(THEMES)} or "
            f"'classic_<theme>' / 'modern_<theme>'"
        )
    eff_style = "classic" if style_name is None else str(style_name).strip().lower()
    if eff_style not in STYLES:
        raise ValueError(f"Unknown style {style_name!r}; expected one of {STYLES}")
    if raw not in THEMES:
        raise ValueError(f"Unknown theme {theme!r}; expected one of {tuple(THEMES)}")
    return eff_style, raw


def apply(
    theme: str = "warm",
    venue: str | None = None,
    font: str = "cm",
    *,
    style: str | None = None,
) -> dict:
    """Apply house style rcParams for `style` ('classic'|'modern') x `theme` ('warm'|'cool'|'white'), optional `venue`, and `font` ('cm'|'times').

    Also accepts shorthand `theme` values: 'classic_warm', 'classic_cool', 'classic_white',
    'modern_warm', 'modern_cool', 'modern_white'.
    """
    global STYLE, VENUE, FONT
    eff_style, eff_theme = _resolve_style_theme(theme, style)
    if font not in ("cm", "times"):
        raise ValueError(f"Unknown font {font!r}; expected 'cm' or 'times'")
    if venue is not None:
        v_key = venue.lower()
        if v_key not in VENUE_W:
            raise ValueError(f"Unknown venue {venue!r}; expected one of {tuple(VENUE_W)}")
        VENUE = v_key
        fig_size = [VENUE_W[v_key][1], round(VENUE_W[v_key][1] * 0.42, 2)]
    else:
        VENUE = None
        fig_size = list(_DEFAULT_FIGSIZE)

    STYLE = eff_style
    FONT = font
    # Keep references held by legacy scripts using 'from style import THEME, REDS, BLUES' current.
    THEME.clear()
    THEME.update(_STYLE_THEMES[(eff_style, eff_theme)])
    _sync_palette(eff_style, eff_theme)

    top_right = bool(THEME["spines_top_right"])
    edge = THEME["edge"]
    grid_col = THEME["grid"]

    if font == "times":
        font_family = _resolve_times_family()
        math_fontset = "stix"
        use_mathtext_fmt = False
    else:
        font_family = ["cmr10", "STIXGeneral"]
        math_fontset = "cm"
        use_mathtext_fmt = True

    mpl.rcParams.update({
        "font.family": font_family,
        "mathtext.fontset": math_fontset,
        "axes.formatter.use_mathtext": use_mathtext_fmt,
        "axes.unicode_minus": True,
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.titleweight": "normal",
        "axes.titlepad": 5,
        "axes.labelsize": 9,
        "axes.labelpad": 3,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.facecolor": THEME["face"],
        "axes.edgecolor": edge,
        "axes.linewidth": 0.9 if top_right else 0.75,
        "axes.spines.top": top_right,
        "axes.spines.right": top_right,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=list(CYCLE)),
        "axes.grid": True,
        "axes.grid.axis": "both",
        "axes.grid.which": "major",
        "grid.linestyle": "-",
        "grid.color": grid_col,
        "grid.linewidth": 0.8 if top_right else 0.65,
        "grid.alpha": 1.0,
        "xtick.color": edge,
        "ytick.color": edge,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5 if top_right else 3.0,
        "ytick.major.size": 3.5 if top_right else 3.0,
        "xtick.major.width": 0.8 if top_right else 0.7,
        "ytick.major.width": 0.8 if top_right else 0.7,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "lines.linewidth": 1.8,
        "lines.markersize": 4.5,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "patch.edgecolor": "none",
        "legend.frameon": True,
        "legend.framealpha": 0.85 if top_right else 0.94,
        "legend.facecolor": THEME["legend_face"],
        "legend.edgecolor": THEME["legend_edge"],
        "legend.fancybox": True,
        "legend.borderpad": 0.45,
        "legend.labelspacing": 0.35,
        "legend.handlelength": 1.9,
        "legend.handletextpad": 0.6,
        "legend.borderaxespad": 0.6,
        "figure.dpi": 150,
        "figure.figsize": fig_size,
        "figure.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "savefig.facecolor": "white",
        "savefig.transparent": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    warnings.filterwarnings("ignore", message="cmr10 font should ideally be used with mathtext")
    return THEME.copy()


def venue_width(venue: str | None = None, col: str = "full") -> float:
    """Return width in inches for `venue` (defaults to active VENUE, else FULL_W/HALF_W)."""
    return _qa.resolve_venue_width(venue=VENUE if venue is None else venue, col=col)


def figsize(height: float = 2.4, col: str = "full", venue: str | None = None) -> tuple[float, float]:
    """Return (width, height) in inches matching the active or specified venue."""
    return (venue_width(venue=venue, col=col), float(height))


def contrast_text(bg, *, base=None) -> str:
    """Choose WCAG-AA ink (active INK, white, or black) for crisp contrast over any solid/RGBA fill."""
    base = THEME["face"] if base is None else base
    c_ink = wcag_contrast_ratio(INK, bg, base=base)
    c_white = wcag_contrast_ratio("white", bg, base=base)
    if max(c_ink, c_white) >= 4.5:
        return INK if c_ink >= c_white else "white"
    return max(("black", "white"), key=lambda fg: wcag_contrast_ratio(fg, bg, base=base))


def tint_cmap(color: str | None = None):
    """Unsigned sequential colormap from panel tint (or pale mist on white) to theme dark or named hue."""
    start = THEME.get("tint_start", THEME["face"])
    if color is None:
        end = THEME.get("tint_end", THEME["dark"])
        name = "tint"
    else:
        named = {
            "blue": BLUE,
            "red": RED,
            "orange": ORANGE,
            "teal": TEAL,
            "purple": PURPLE,
            "gold": GOLD,
            "slate": SLATE,
            "green": GREEN,
        }
        end = named.get(color.lower(), color)
        name = f"tint_{color.lower().lstrip('#')}"
    return LinearSegmentedColormap.from_list(name, [start, end])


def diverging_cmap():
    """Signed values: dark red/orange <- negative, neutral center at 0, positive -> dark blue.
    Pair with matplotlib.colors.TwoSlopeNorm(0, -lim, lim)."""
    # An odd number of samples places neutral exactly at 0.5.
    return LinearSegmentedColormap.from_list(
        "diverge", [*reversed(REDS), THEME["legend_face"], *BLUES], N=257
    )


def align_xlabels(fig, axes):
    """Align x-axis labels of a row of axes onto a single baseline.
    Safely ignores axes whose xlabel is empty."""
    labeled = [ax for ax in axes if ax.get_xlabel().strip()]
    if len(labeled) < 2:
        return
    # Keep the tick extents in sync when a vector backend remeasures them at save time.
    fig.align_xlabels(labeled)
    fig.canvas.draw()
    baselines = []
    for ax in labeled:
        label = ax.xaxis.label
        shift = 0.0
        if label.get_verticalalignment() != "baseline":
            before = label.get_window_extent().y1
            label.set_verticalalignment("baseline")
            shift = label.get_window_extent().y1 - before
            ax.xaxis.labelpad += shift * 72.0 / fig.dpi
        baselines.append(_xlabel_y(ax) - shift)
    # MathText and ordinary text can have different descents. Align their anchors,
    # not the lower edge of the bounding box.
    lowest = min(baselines)
    for ax, y in zip(labeled, baselines):
        ax.xaxis.labelpad += (y - lowest) * 72.0 / fig.dpi


def _xlabel_y(ax):
    label = ax.xaxis.label
    if label.get_verticalalignment() == "baseline":
        return label.get_transform().transform(label.get_position())[1]
    return label.get_window_extent().y0


def no_grid(ax, facecolor="white"):
    """Disable grid lines and set panel background (default white)."""
    ax.grid(False, which="both")
    if facecolor is not None:
        ax.set_facecolor(facecolor)


def audit_figure(
    fig,
    pdf_path: str | None = None,
    min_pt: float = 6.3,
    venue: str | None = None,
    col: str = "full",
    check_wcag: bool | float = False,
    allow_raster: bool = False,
    strict: bool = False,
    svg_path: str | None = None,
) -> dict:
    """Run dual-engine automated QA (Matplotlib + PyMuPDF PDF + optional WCAG & SVG)."""
    eff_venue = VENUE if venue is None else venue
    return _qa.audit_figure(
        fig,
        pdf_path=pdf_path,
        min_pt=min_pt,
        venue=eff_venue,
        col=col,
        check_wcag=check_wcag,
        allow_raster=allow_raster,
        strict=strict,
        svg_path=svg_path,
        theme_name=THEME.get("name", "custom"),
    )


class _HaloStroke(pe.Stroke):
    """Draw the outline once, leaving the fill to a real PDF text object."""

    def draw_path(self, renderer, gc, tpath, affine, rgbFace):
        super().draw_path(renderer, gc, tpath, affine, None)


def _save_editable_pdf(fig, path, **save_opts):
    """Render the halo first, then typeset the original characters as selectable text."""
    with ExitStack() as restore:
        for label in fig.findobj(Text):
            effects = label.get_path_effects() or []
            if len(effects) != 1 or not isinstance(effects[0], pe.withStroke):
                continue

            def draw(renderer, label=label, original=label.draw):
                original(renderer)
                # Copy after layout so the glyphs stay aligned even on tick labels.
                native = copy(label)
                native.set_bbox(None)
                native.set_path_effects([])
                Text.draw(native, renderer)

            if "draw" in vars(label):
                restore.callback(setattr, label, "draw", label.draw)
            else:
                restore.callback(delattr, label, "draw")
            restore.callback(label.set_path_effects, effects)
            label.set_path_effects([_HaloStroke(**effects[0]._gc)])
            label.draw = draw
        fig.savefig(path, **save_opts)


def _save_editable_svg(fig, path, **save_opts):
    """Keep math characters portable and draw annotation halos as SVG strokes."""
    halos = {}
    svg_family = (
        list(mpl.rcParams["font.family"])
        if FONT == "times"
        else ["STIXGeneral", "Times New Roman", "serif"]
    )
    with mpl.rc_context({"svg.fonttype": "none", "mathtext.fontset": "stix",
                         "font.family": svg_family}), ExitStack() as restore:
        for artist in fig.findobj(Text):
            # Computer Modern's legacy math slots can export e.g. ¡ instead of −.
            if artist.get_math_fontfamily() == "cm":
                restore.callback(artist.set_math_fontfamily, "cm")
                artist.set_math_fontfamily("stix")
            # \mathdefault on numeric ticks also consults the ordinary text
            # family. A legacy cmr10 fallback can encode the minus as U+00A1.
            family = artist.get_fontfamily()
            if "cmr10" in family:
                restore.callback(artist.set_fontfamily, family)
                artist.set_fontfamily(mpl.rcParams["font.family"])
            text = artist.get_text()
            if "$" in text and artist.get_parse_math() and not artist.get_usetex():
                portable = text.replace(r"\mathcal{", r"\mathscr{").replace(
                    r"\mathbb{E}", r"\mathrm{\mathbb{E}}")
                if portable != text:
                    restore.callback(artist.set_text, text)
                    artist.set_text(portable)

            # Matplotlib normally turns a Text with path effects into outlines.
            effects = artist.get_path_effects() or []
            if len(effects) != 1 or not isinstance(effects[0], pe.withStroke):
                continue
            gc = effects[0]._gc
            color = to_rgba(gc.get("foreground", artist.get_color()))
            width = float(gc.get("linewidth", 1.0))
            gid = f"figkit-halo-{len(halos)}"
            halos[gid] = (artist.get_gid() or gid, to_hex(color), color[3], width)
            restore.callback(artist.set_gid, artist.get_gid())
            restore.callback(artist.set_path_effects, effects)
            artist.set_gid(gid)
            artist.set_path_effects([])

        stream = StringIO()
        fig.savefig(stream, format="svg", **save_opts)

    svg = stream.getvalue().replace("font-family: 'STIXGeneral';",
                                    "font-family: 'STIXGeneral', 'Cambria Math', 'Times New Roman', serif;")
    for gid, (original, color, alpha, width) in halos.items():
        svg = svg.replace(
            f'<g id="{gid}">',
            f'<g id={quoteattr(original)} stroke="{color}" stroke-opacity="{alpha:g}" '
            f'stroke-width="{width:g}" stroke-linejoin="round" paint-order="stroke fill">',
        )
    with open(path, "w", encoding="utf-8", newline="\n") as output:
        output.write(svg)


def save(
    fig,
    name: str,
    outdir: str = "figs",
    dpi: int = 300,
    svg: bool = False,
    audit: bool = False,
    venue: str | None = None,
    col: str = "full",
    print_sim: bool = False,
    close: bool = False,
    strict: bool = False,
    check_wcag: bool | float = False,
    allow_raster: bool = False,
    *,
    formats=None,
    min_pt: float = 6.3,
):
    """Save figure as PNG + PDF (and optional SVG / 150 DPI print simulation / QA audit).

    Backward compatible with `save(fig, name)`, `save(fig, name, outdir)`, and
    `save(fig, name, close=True)`. Use `formats=("svg",)` for an editable SVG alone.
    `svg=True` adds SVG to the chosen formats. Requesting a print simulation requires PDF.
    Returns the report when audit, strict, check_wcag or print_sim is requested, else None.
    """
    try:
        if formats is None:
            formats = ("png", "pdf")
        if isinstance(formats, str):
            formats = (formats,)
        selected = set(formats)
        if svg:
            selected.add("svg")
        if not selected or not selected <= {"png", "pdf", "svg"}:
            raise ValueError("formats must contain one or more of 'png', 'pdf', 'svg'")
        if print_sim and "pdf" not in selected:
            raise ValueError("print_sim requires 'pdf' in formats")

        eff_venue = VENUE if venue is None else venue
        _qa.resolve_venue_width(eff_venue, col)
        os.makedirs(outdir, exist_ok=True)
        # Some mplot3d versions omit rotated 3D axis labels from the tight bounding box.
        labels_3d = [
            axis.label
            for ax in fig.axes
            if ax.name == "3d"
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis)
            if axis.get_label_text()
        ]
        save_opts = (
            dict(
                bbox_extra_artists=fig.get_default_bbox_extra_artists() + labels_3d,
                pad_inches=0.12,
            )
            if labels_3d
            else {}
        )
        paths = {ext: os.path.join(outdir, f"{name}.{ext}") for ext in selected}
        if "png" in paths:
            fig.savefig(paths["png"], dpi=dpi, **save_opts)
        if "pdf" in paths:
            _save_editable_pdf(fig, paths["pdf"], **save_opts)
        if "svg" in paths:
            _save_editable_svg(fig, paths["svg"], **save_opts)

        if audit or print_sim or strict or check_wcag is not False:
            rep = audit_figure(
                fig,
                pdf_path=paths.get("pdf"),
                min_pt=min_pt,
                venue=eff_venue,
                col=col,
                check_wcag=check_wcag,
                allow_raster=allow_raster,
                strict=False,
                svg_path=paths.get("svg"),
            )
            if print_sim:
                tag = eff_venue.lower() if eff_venue is not None else col
                sim_path = os.path.join(outdir, f"{name}_{tag}_print.png")
                try:
                    rep["print_sim_path"] = render_print_sim(
                        paths["pdf"], out_path=sim_path, venue=eff_venue, col=col, dpi=150
                    )
                except ImportError:
                    rep["print_sim_error"] = "PyMuPDF (fitz) not installed"
            if strict and not rep["PASS"]:
                raise AssertionError(f"Figure QA failed ({name}): {'; '.join(rep['issues'])}")
            return rep
        return None
    finally:
        if close:
            plt.close(fig)


def check_row(fig, axes, tol_pt: float = 1.0) -> float:
    """Axes boxes share top/bottom and x-labels share one baseline. Returns worst
    mismatch in pt; warns above tol_pt. Call right before save()."""
    axes = list(axes)
    if len(axes) < 2:
        return 0.0
    fig.canvas.draw()
    to_pt = 72.0 / fig.dpi
    boxes = [ax.get_window_extent() for ax in axes]
    tops = [b.y1 for b in boxes]
    bots = [b.y0 for b in boxes]
    has_label = [bool(ax.get_xlabel().strip()) for ax in axes]
    worst = max(max(tops) - min(tops), max(bots) - min(bots)) * to_pt
    if any(has_label) and not all(has_label):
        print("check_row: some panels have an x-label and some do not")
        worst = max(worst, 99.0)
    if all(has_label):
        lab = [_xlabel_y(ax) for ax in axes]
        worst = max(worst, (max(lab) - min(lab)) * to_pt)
    if worst > tol_pt:
        print("check_row: row misaligned by %.1f pt" % worst)
    return round(float(worst), 2)


# ---------------------------------------------------------------- helpers ----
def bb():
    """Borderless tinted background for in-panel annotations."""
    return dict(boxstyle="round,pad=0.2", fc=THEME["legend_face"], ec="none", alpha=0.92)


def infobox():
    """Framed box for a one-line panel readout."""
    return dict(boxstyle="round,pad=0.25", fc=THEME["legend_face"], ec=THEME["legend_edge"], lw=0.55)


def dot(color, ms: float = 4.5, mec="white", mew: float = 0.9, **kw):
    """Marker kwargs for highlighted points: filled, white edge."""
    out = {"marker": "o", "ms": ms, "color": color, "mec": mec, "mew": mew}
    if "linestyle" not in kw:
        out["ls"] = "none"
    out.update(kw)
    return out


def hollow_dot(color, ms: float = 5.0, mew: float = 1.1, mfc="white", **kw):
    """Marker kwargs for isolated reference baselines: white fill, colored edge."""
    out = {"marker": "o", "ms": ms, "mfc": mfc, "mec": color, "mew": mew}
    if "linestyle" not in kw:
        out["ls"] = "none"
    out.update(kw)
    return out


def halo(lw: float = 2.2, color="white"):
    """Stroke path-effect to keep annotations legible over curves and gridlines."""
    return [pe.withStroke(linewidth=lw, foreground=color)]


def repel(vals, min_gap: float, bounds=None, max_iter: int = 200):
    """Separate labels with minimum displacement while preserving their order.

    If the bounds are too narrow, use all available space with equal gaps.
    The exact solution no longer needs the legacy max_iter argument.
    """
    arr = np.asarray(vals, dtype=float)
    if arr.ndim != 1:
        raise ValueError("vals must be one-dimensional")
    lo, hi = (-np.inf, np.inf) if bounds is None else map(float, bounds)
    if lo > hi:
        raise ValueError("Lower bound exceeds upper bound")
    if len(arr) <= 1 or min_gap <= 0:
        return np.clip(arr, lo, hi)

    order = np.argsort(arr, kind="mergesort")
    out = np.empty_like(arr)
    offsets = np.arange(len(arr)) * min_gap
    if offsets[-1] >= hi - lo:
        out[order] = np.linspace(lo, hi, len(arr))
        return out

    # Subtracting the required gaps turns the problem into isotonic regression.
    # Pool adjacent violating blocks, then clamp their means to the feasible range.
    means, counts = [], []
    for value in arr[order] - offsets:
        means.append(value)
        counts.append(1)
        while len(means) > 1 and means[-2] > means[-1]:
            right, count = means.pop(), counts.pop()
            counts[-1] += count
            means[-1] += (right - means[-1]) * count / counts[-1]
    out[order] = np.repeat(np.clip(means, lo, hi - offsets[-1]), counts) + offsets
    return out


def shade_interp(ax, a, L, chord, alpha: float = 0.45):
    """Blue where the curve is below the chord (gain), red/orange above (barrier / loss)."""
    ax.fill_between(a, L, chord, where=L <= chord, color=BLUES[0], alpha=alpha, lw=0, interpolate=True)
    ax.fill_between(a, L, chord, where=L > chord, color=REDS[0], alpha=alpha, lw=0, interpolate=True)


def r_half(x: float, nd: int = 1) -> float:
    """Decimal ROUND_HALF_UP (avoids binary float banker's rounding like 84.25 -> 84.2)."""
    xf = float(x)
    if not np.isfinite(xf):
        return xf
    q = Decimal(1).scaleb(-nd)
    return float(Decimal(repr(xf)).quantize(q, rounding=ROUND_HALF_UP)) + 0.0


def fmt_num(x: float, nd: int = 1, sign: bool = False) -> str:
    """Format number using ROUND_HALF_UP and true Unicode minus."""
    v = r_half(x, nd)
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace("-", "\u2212")


def fmt_pct(x: float, nd: int = 1, sign: bool = False) -> str:
    """Format percentage (already in 0-100 units) using ROUND_HALF_UP and true Unicode minus."""
    return fmt_num(x, nd=nd, sign=sign) + "%"


def label_values(
    ax,
    xs,
    ys,
    fmt="{:.2f}",
    dy=0.0,
    fontsize: float = 7,
    color=None,
    *,
    yerr=None,
    align_y: float | None = None,
    log_mult: float = 1.18,
    **kw,
):
    """Value labels above/below points or bars; supports `yerr`, `align_y`, and log-y clearance."""
    col = INK2 if color is None else color
    ys_arr = np.asarray(ys, dtype=float)
    dys = np.broadcast_to(np.asarray(dy, float), ys_arr.shape)
    errs = np.zeros_like(ys_arr) if yerr is None else np.broadcast_to(np.asarray(yerr, float), ys_arr.shape)
    is_log = ax.get_yscale() == "log"
    m = _FLOAT_FMT_RE.match(fmt) if isinstance(fmt, str) else None
    for x, y, d, e in zip(xs, ys_arr, dys, errs):
        if callable(fmt):
            txt = str(fmt(float(y)))
        elif m is not None:
            sign_flag = bool(m.group(1))
            nd = int(m.group(2))
            suffix = m.group(3)
            txt = fmt_num(float(y), nd=nd, sign=sign_flag) + suffix
        else:
            txt = fmt.format(y)
            if txt.startswith("-") and float(y) < 0:
                txt = "\u2212" + txt[1:]
        if align_y is not None:
            pos_y = float(align_y)
            va_default = "bottom"
        elif is_log and float(y) > 0:
            base_y = float(y) + (float(e) if d >= 0 else -float(e))
            base_y = max(base_y, 1e-300)
            if d > 0:
                factor = float(d) if float(d) > 1.0 else float(log_mult)
                pos_y = base_y * factor
            elif d < 0:
                pos_y = base_y / float(log_mult)
            else:
                pos_y = base_y * float(log_mult)
            va_default = "bottom" if d >= 0 else "top"
        else:
            pos_y = float(y) + (float(e) if d >= 0 else -float(e)) + float(d)
            va_default = "bottom" if d >= 0 else "top"
        tkw = dict(ha="center", va=va_default, fontsize=fontsize, color=col)
        tkw.update(kw)
        ax.text(x, pos_y, txt, **tkw)


def outer_labels_only(axes, xlabel: str | None = None, ylabel: str | None = None):
    """Hide redundant interior tick labels/axis labels on a 1D or 2D grid of Axes."""
    arr = np.asarray(axes, dtype=object)
    if arr.ndim == 1 and arr.size > 1:
        specs = [a.get_subplotspec() if hasattr(a, "get_subplotspec") else None for a in arr]
        if all(s is not None for s in specs):
            rows = {s.rowspan.start for s in specs}
            cols = {s.colspan.start for s in specs}
            if len(rows) > 1 and len(cols) == 1:
                arr = arr.reshape(-1, 1)
    grid = np.atleast_2d(arr)
    nrows, ncols = grid.shape
    for r in range(nrows):
        for c in range(ncols):
            ax = grid[r, c]
            if ax is None:
                continue
            if r < nrows - 1:
                ax.tick_params(axis="x", labelbottom=False)
                ax.set_xlabel("")
            elif xlabel is not None:
                ax.set_xlabel(xlabel)
            if c > 0:
                ax.tick_params(axis="y", labelleft=False)
                ax.set_ylabel("")
            elif ylabel is not None:
                ax.set_ylabel(ylabel)
    return axes


def bottom_legend(fig, handles=None, labels=None, *, ncol: int | None = None, y: float = -0.02, fontsize: float = 7.5, **kw):
    """Place a clean centered figure-level legend below the panels."""
    if handles is None or labels is None:
        seen = {}
        for ax in fig.axes:
            hs, ls = ax.get_legend_handles_labels()
            for h, l in zip(hs, ls):
                if l and not l.startswith("_") and l not in seen:
                    seen[l] = h
        labels = list(seen.keys())
        handles = list(seen.values())
    if not handles:
        return None
    n_cols = min(len(handles), 5) if ncol is None else int(ncol)
    leg_kw = dict(loc="upper center", bbox_to_anchor=(0.5, float(y)), ncol=n_cols, fontsize=fontsize)
    leg_kw.update(kw)
    return fig.legend(handles, labels, **leg_kw)


def add_ref_band(ax, lo: float, hi: float, *, orientation: str = "h", color=None, alpha: float = 0.22, label: str | None = None, zorder: float = 0.5):
    """Shade a pale horizontal or vertical equivalence / tolerance reference band."""
    if orientation not in ("h", "v"):
        raise ValueError(f"orientation must be 'h' or 'v', got {orientation!r}")
    col = BLUES[0] if color is None else color
    fn = ax.axhspan if orientation == "h" else ax.axvspan
    return fn(float(lo), float(hi), color=col, alpha=alpha, lw=0, label=label, zorder=zorder)


def group_brackets(ax, groups, *, y: float = -0.16, h: float = 0.04, fontsize: float = 7.0, color=None, lw: float = 0.8):
    """Draw pure-vector hierarchical group brackets below the x-axis (`groups=[(label, x0, x1), ...]`)."""
    col = INK2 if color is None else color
    trans = ax.get_xaxis_transform()
    artists = []
    for label, x0, x1 in groups:
        xs = [float(x0), float(x0), float(x1), float(x1)]
        ys = [float(y) + float(h), float(y), float(y), float(y) + float(h)]
        (line,) = ax.plot(xs, ys, color=col, lw=lw, transform=trans, clip_on=False, solid_capstyle="butt")
        txt = ax.text(
            0.5 * (float(x0) + float(x1)),
            float(y) - 0.02,
            str(label),
            ha="center", va="top", fontsize=fontsize, color=col,
            transform=trans, clip_on=False,
        )
        artists.append((line, txt))
    return artists


def break_marks(ax_top, ax_bot, size: float = 7):
    """Diagonal cut marks for a broken y-axis (top panel above bottom panel)."""
    edge = THEME.get("edge", "black")
    kw = dict(
        marker=[(-1, -0.5), (1, 0.5)],
        markersize=size,
        linestyle="none",
        color=edge,
        mec=edge,
        mew=0.9,
        clip_on=False,
    )
    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)
    ax_top.tick_params(axis="x", labelbottom=False, length=0)
    xs = [0, 1] if ax_top.spines["right"].get_visible() else [0]
    ax_top.plot(xs, [0] * len(xs), transform=ax_top.transAxes, **kw)
    ax_bot.plot(xs, [1] * len(xs), transform=ax_bot.transAxes, **kw)
