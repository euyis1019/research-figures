"""Render T1–T60 and build contact sheets across style families and background themes.

Examples:
    python templates/make_gallery.py warm --style classic --audit
    python templates/make_gallery.py white --style modern --venue acl --audit
    python templates/make_gallery.py --all-themes --style modern --out-dir ./previews
    python templates/make_gallery.py --styles-sheet --out-dir templates/figs

A single theme writes directly into --out-dir, or build/<theme> by default.
--all-themes creates one subdirectory per theme under --out-dir or build.
--styles-sheet builds the 2x3 Style x Theme showcase matrix (gallery_styles.png).
"""
from importlib import import_module
from pathlib import Path
import sys
import tempfile

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

if __package__:
    from ._render import BUILD, HERE, parse_args, render, style
else:
    from _render import BUILD, HERE, parse_args, render, style

LABELS = {
    "t1": "Training curves and error trends",
    "t2": "Loss along an interpolation path",
    "t3": "Loss landscapes and trajectory averages",
    "t4": "Slope chart with separated labels",
    "t5": "Categorical bars and checkpoint scores",
    "t6": "Lollipops and a broken axis",
    "t7": "Learning rate schedules",
    "t8": "Evidence by layer",
    "t9": "Categories on a logarithmic scale",
    "t10": "Theory and simulation",
    "t11": "Step functions and log-log comparison",
    "t12": "Grouped bars and a leaderboard",
    "t13": "Annotated heatmap and regression",
    "t14": "Absolute gain and recovered share",
    "t15": "Inclusion matrix and update weights",
    "t16": "Stacked loss gaps and distance bound",
    "t17": "Grouped sweeps and power-law fits",
    "t18": "Orthogonal 2D loss contour slices",
    "t19": "Intersecting 3D parameter slices",
    "t20": "Floor contours and 3D loss height",
    "t21": "Conceptual curved-valley schematic",
    "t22": "Factorial crossover and peak sweeps",
    "t23": "Multi-model milestone dumbbell matrix",
    "t24": "Low-rank subspace recovery curves",
    "t25": "Cubic-Bezier alluvial share ribbon",
    "t26": "X-crossing state-feedback curves",
    "t27": "Zero-crossing polarity CI dumbbell",
    "t28": "Unit-area P = M x q decomposition",
    "t29": "Multi-trajectory discrete state raster",
    "t30": "Paired group-slope trajectories",
    "t31": "Raincloud distribution and significance",
    "t32": "Subgroup effect-size forest plot",
    "t33": "Six-benchmark polar radar profile",
    "t34": "Accuracy-latency Pareto frontier",
    "t35": "Component ablation with drop arrows",
    "t36": "Print-safe hatched 100% composition",
    "t37": "ROC curves with 95% CI bands",
    "t38": "Calibration reliability and ECE",
    "t39": "Vector confusion matrix",
    "t40": "Deterministic vector method schematic",
    "t41": "Dual-polarity benchmark heatmap table",
    "t42": "2D bubble / dot matrix",
    "t43": "Volcano differential attribution",
    "t44": "Signed diverging delta bars",
    "t45": "Ridgeline stacked KDE densities",
    "t46": "Hatched cumulative area timeline",
    "t47": "Color-locked dual-Y trade-off",
    "t48": "Kaplan-Meier retention curves",
    "t49": "2D dual-manifold KDE schematic",
    "t50": "Vector protocol timeline",
    "t51": "Perspective dual-series ridge waterfall",
    "t52": "Focus+context KDE and grouped summary",
    "t53": "3D oblique subspace projection",
    "t54": "Paired bar small-multiples matrix",
    "t55": "Paired minimal-edit divergence",
    "t56": "Stacked component count bars",
    "t57": "Threshold-referenced exact beeswarm",
    "t58": "Normalized benchmark tracks",
    "t59": "Directed before-to-after shifts",
    "t60": "2x2 shared-depth diagnostics & symlog gap",
}

STYLES_SHOWCASE_TEMPLATES = (
    "t1_curve_row",
    "t18_orthogonal_slices",
    "t31_raincloud_sig",
    "t54_paired_bar_matrix",
)


def _write_sheet(paths, destination, theme, venue, font="cm", style_family="classic"):
    """Keep headings aligned and reserve a centered slot for an odd final panel."""
    dpi = 150
    tile, gap = 900, 44
    width = 2 * tile + 3 * gap
    rows = []
    for start in range(0, len(paths), 2):
        row = []
        for path in paths[start:start + 2]:
            with Image.open(path) as source:
                source.thumbnail((tile, 500), getattr(Image, "Resampling", Image).LANCZOS)
                row.append((path.stem, np.asarray(source.convert("RGB"))))
        rows.append(row)

    height = 92 + sum(max(im.shape[0] for _, im in row) + 94 for row in rows)
    fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="white")
    text = dict(fontfamily="DejaVu Sans", ha="left", va="top")
    heading = f"Research figures  /  {style_family} / {theme}"
    if venue:
        pretty = {"neurips": "NeurIPS", "nature": "Nature", "science": "Science"}
        heading += "  /  " + pretty.get(venue.lower(), venue.upper())
    if font and font != "cm":
        heading += "  /  " + ("Times" if font == "times" else font)
    fig.text(gap / width, 1 - 24 / height, heading, weight="bold", size=15, **text)
    top = 92
    for row in rows:
        box_h = max(im.shape[0] for _, im in row)
        x = gap if len(row) == 2 else (width - tile) / 2
        for stem, im in row:
            h, w = im.shape[:2]
            left = x + (tile - w) / 2
            number, label = stem.split("_", 1)
            title = number.upper() + "   " + LABELS.get(number, label.replace("_", " ").capitalize())
            fig.text(x / width, 1 - top / height, title, size=10, color=style.INK2, **text)
            bottom = height - top - 42 - (box_h + h) / 2
            ax = fig.add_axes([left / width, bottom / height, w / width, h / height])
            ax.set_axis_off()
            ax.imshow(im, interpolation="none")
            x += tile + gap
        top += box_h + 94
    # The template style uses tight cropping. The sheet has its own pixel margins.
    with mpl.rc_context({"savefig.bbox": None}):
        fig.savefig(destination, dpi=dpi, facecolor="white")


def build_styles_sheet(
    destination,
    *,
    templates=STYLES_SHOWCASE_TEMPLATES,
    venue=None,
    font="cm",
    audit=False,
):
    """Build a crisp 2x3 Style Family (classic|modern) x Theme (warm|cool|white) showcase matrix."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    presets = [(s, t) for s in style.STYLES for t in ("warm", "cool", "white")]
    resample = getattr(Image, "Resampling", Image).LANCZOS

    rendered: dict[tuple[str, str], list[tuple[str, np.ndarray]]] = {}
    tile_w, tile_h = 430, 240

    with tempfile.TemporaryDirectory(prefix="figkit_styles_sheet_") as td:
        tmp = Path(td)
        for st, th in presets:
            sub = tmp / f"{st}_{th}"
            sub.mkdir(parents=True, exist_ok=True)
            items = []
            for stem in templates:
                mod = import_module(f".{stem}", __package__) if __package__ else import_module(stem)
                render(mod.draw, stem, th, sub, venue=venue, audit=audit, svg=False, font=font, style=st)
                with Image.open(sub / f"{stem}.png") as src:
                    src.thumbnail((tile_w, tile_h), resample)
                    items.append((stem.split("_", 1)[0].upper(), np.asarray(src.convert("RGB"))))
            rendered[(st, th)] = items

    dpi = 150
    inner_gap = 14
    card_pad = 18
    card_hdr = 44
    card_w = 2 * tile_w + inner_gap + 2 * card_pad
    card_h = card_hdr + 2 * tile_h + inner_gap + 2 * card_pad
    col_gap = 28
    row_gap = 36
    outer_x = 36
    top_hdr = 82
    bottom_pad = 30

    width = 3 * card_w + 2 * col_gap + 2 * outer_x
    height = top_hdr + 2 * card_h + row_gap + bottom_pad

    fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#f8fafc")
    fig.text(
        outer_x / width, 1.0 - 22 / height,
        "research-figures  ·  2 Style Families × 3 Background Palettes (6 Presets)",
        fontfamily="DejaVu Sans", weight="bold", size=17, color="#172E45", ha="left", va="top",
    )
    fig.text(
        outer_x / width, 1.0 - 52 / height,
        "Top row: style='classic' (4-side boxed editorial, classic hues)   ·   Bottom row: style='modern' (open Tufte spines, Brewing low-glare palette)",
        fontfamily="DejaVu Sans", size=10.5, color="#52677C", ha="left", va="top",
    )

    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg_ax.set_xlim(0, width)
    bg_ax.set_ylim(0, height)
    bg_ax.set_axis_off()

    subtitles = {
        ("classic", "warm"): "classic / warm   (default · #eee7dd)",
        ("classic", "cool"): "classic / cool   (#eaeaf2)",
        ("classic", "white"): "classic / white   (#ffffff · boxed)",
        ("modern", "warm"): "modern / warm   (#f7f3ec · open)",
        ("modern", "cool"): "modern / cool   (#f1f5f9 · open)",
        ("modern", "white"): "modern / white   (Brewing · #ffffff)",
    }

    for r_idx, st in enumerate(style.STYLES):
        card_top = top_hdr + r_idx * (card_h + row_gap)
        card_y_bottom = height - card_top - card_h
        for c_idx, th in enumerate(("warm", "cool", "white")):
            card_x = outer_x + c_idx * (card_w + col_gap)
            border_col = "#222222" if st == "classic" else "#215D9C"
            bg_ax.add_patch(FancyBboxPatch(
                (card_x, card_y_bottom), card_w, card_h,
                boxstyle="round,pad=0,rounding_size=10",
                facecolor="white", edgecolor=border_col, linewidth=1.2, zorder=1,
            ))
            fig.text(
                (card_x + card_pad) / width,
                1.0 - (card_top + 14) / height,
                subtitles[(st, th)],
                fontfamily="DejaVu Sans", weight="bold", size=11,
                color="#262626" if st == "classic" else "#172E45",
                ha="left", va="top",
            )
            items = rendered[(st, th)]
            for idx, (_, im) in enumerate(items[:4]):
                sr, sc = divmod(idx, 2)
                slot_x = card_x + card_pad + sc * (tile_w + inner_gap)
                slot_top = card_top + card_hdr + sr * (tile_h + inner_gap)
                h, w = im.shape[:2]
                px_left = slot_x + (tile_w - w) / 2.0
                px_bottom = height - slot_top - (tile_h + h) / 2.0
                ax = fig.add_axes([px_left / width, px_bottom / height, w / width, h / height])
                ax.set_axis_off()
                ax.imshow(im, interpolation="none")

    with mpl.rc_context({"savefig.bbox": None}):
        fig.savefig(destination, dpi=dpi, facecolor="#f8fafc")
    print("wrote", destination)
    return destination


def build_gallery(theme, out_dir=None, venue=None, audit=False, svg=True, font="cm", *, style_family="classic"):
    """Build a complete gallery and return the names of any failed templates."""
    if "_" in str(theme):
        style_family, theme = str(theme).split("_", 1)
    if theme not in style.THEMES:
        raise ValueError(f"Unknown theme {theme!r}")
    if style_family not in style.STYLES:
        raise ValueError(f"Unknown style {style_family!r}")
    scripts = sorted(HERE.glob("t[1-9]*_*.py"), key=lambda p: int(p.stem.split("_")[0][1:]))
    if not scripts:
        raise RuntimeError(f"No figure templates in {HERE}")
    folder = BUILD / theme if out_dir is None else Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    failed = []
    pngs = []
    for script in scripts:
        try:
            module = import_module(f".{script.stem}", __package__) if __package__ else import_module(script.stem)
            stats = render(
                module.draw, script.stem, theme, folder, venue, audit, svg,
                font=font, style=style_family,
            )
            pngs.append(folder / (script.stem + ".png"))
        except Exception as exc:
            failed.append(script.name)
            print(f"[{style_family}/{theme}] {script.name} FAILED: {exc}", file=sys.stderr)
            continue
        print(f"[{style_family}/{theme}] {script.name} ok")
        for key, value in stats.items():
            print("   ", key, value)
    # A failed run must never silently rebuild the sheet using old files.
    if not failed:
        name = "gallery.png" if theme == "warm" else f"gallery_{theme}.png"
        _write_sheet(pngs, folder / name, theme, venue, font=font, style_family=style_family)
        print("wrote", folder / name)
    return failed


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    styles_sheet = False
    if "--styles-sheet" in raw_argv:
        styles_sheet = True
        raw_argv = [a for a in raw_argv if a != "--styles-sheet"]
    args = parse_args(__doc__, gallery=True, argv=raw_argv)
    plt.switch_backend("Agg")
    if styles_sheet:
        dest_dir = BUILD if args.out_dir is None else Path(args.out_dir)
        build_styles_sheet(dest_dir / "gallery_styles.png", venue=args.venue, font=args.font, audit=args.audit)
        return
    failed = []
    themes = tuple(style.THEMES) if args.all_themes else [args.theme]
    for theme in themes:
        folder = args.out_dir
        if args.all_themes and folder is not None:
            folder = folder / theme
        bad = build_gallery(
            theme, folder, args.venue, args.audit, args.svg,
            font=args.font, style_family=args.style,
        )
        if bad:
            failed.append(f"{args.style}/{theme}: {', '.join(bad)}")
    if failed:
        sys.exit("Failed templates: " + "; ".join(failed))


if __name__ == "__main__":
    main()
