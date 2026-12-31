"""Shared command-line, data-adapter, and export code for T0–T60 and their gallery."""
import argparse
import inspect
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
sys.path.insert(0, str(HERE.parent))

from figkit import io, style as _style
style = _style
import matplotlib.pyplot as plt


def parse_args(description, *, gallery=False, argv=None):
    parser = argparse.ArgumentParser(description=description)
    themes = tuple(_style.THEMES) + tuple(f"{s}_{t}" for s in _style.STYLES for t in _style.THEMES)
    parser.add_argument("theme_pos", nargs="?", choices=themes, metavar="THEME",
                        help="warm (default), cool, white, or shorthand classic_*/modern_*")
    parser.add_argument("--theme", choices=themes)
    parser.add_argument("--style", choices=_style.STYLES, default=None,
                        help="style family: classic (default, boxed editorial) or modern (open-spine Brewing)")
    if gallery:
        parser.add_argument("--all-themes", action="store_true",
                            help="render every theme into its own subdirectory")
    else:
        parser.add_argument("--data", type=Path, default=None,
                            help="path to .json, .npz, .csv, or .tsv input data")
        parser.add_argument("--dump-data", nargs="?", const="-", default=None, metavar="PATH",
                            help="write template default_data() JSON to stdout or PATH and exit")
        parser.add_argument("--schema", action="store_true",
                            help="print template DATA_SCHEMA and exit")
        parser.add_argument("--name", type=str, default=None,
                            help="override output filename stem")
        parser.add_argument("--print-sim", action="store_true",
                            help="also render a 150 DPI print-size PNG simulation")
    parser.add_argument("--venue", type=str.lower, choices=tuple(style.VENUE_W))
    parser.add_argument("--font", type=str.lower, choices=("cm", "times"), default="cm",
                        help="cm (default, Computer Modern) or times (Times New Roman + STIX)")
    parser.add_argument("--out-dir", type=Path, metavar="DIR",
                        help="destination (default: build/<theme>/ next to this script)")
    parser.add_argument("--pdf", action="store_true", help="accepted for compatibility, PDF is always written")
    parser.add_argument("--svg", action=argparse.BooleanOptionalAction, default=True,
                        help="save editable SVG alongside PNG and PDF (default: enabled)")
    parser.add_argument("--audit", action="store_true", help="fail if a figure fails QA")
    args = parser.parse_args(argv)
    if gallery and args.all_themes and (args.theme or args.theme_pos):
        parser.error("choose --all-themes or a single theme")
    if args.theme and args.theme_pos and args.theme != args.theme_pos:
        parser.error("conflicting themes supplied")
    args.theme = args.theme or args.theme_pos or "warm"
    if "_" in args.theme:
        sh_style, sh_theme = args.theme.split("_", 1)
        if args.style and args.style != sh_style:
            parser.error(f"conflicting --style {args.style!r} and shorthand theme {args.theme!r}")
        args.style = sh_style
        args.theme = sh_theme
    else:
        args.style = args.style or "classic"
    return args


def _invoke_draw(draw, data=None):
    sig = inspect.signature(draw)
    params = sig.parameters
    accepts_data = "data" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_data:
        return draw(data=data)
    if data is not None:
        raise TypeError(f"{draw.__qualname__} does not accept a `data` argument")
    return draw()


def render(
    draw,
    stem,
    theme="warm",
    out_dir=None,
    venue=None,
    audit=False,
    svg=True,
    font="cm",
    *,
    style="classic",
    data=None,
    name=None,
    print_sim=False,
):
    """Render a template's draw() function and return its measured statistics."""
    applied = _style.apply(theme, venue=venue, font=font, style=None if "_" in str(theme) else style)
    folder = BUILD / applied["name"] if out_dir is None else Path(out_dir)
    out_stem = name or stem
    fig, stats = _invoke_draw(draw, data=data)
    report = _style.save(
        fig,
        out_stem,
        folder,
        svg=svg,
        venue=venue,
        audit=audit,
        print_sim=print_sim,
        strict=audit,
        check_wcag=audit,
        close=True,
    )
    if report is not None:
        stats["audit_pass"] = report["PASS"]
    return stats


def run_cli(draw, filename, *, default_data_fn=None, schema=None, argv=None):
    """Run standard template CLI supporting --data, --dump-data, --schema, --name, --print-sim."""
    args = parse_args(draw.__doc__, argv=argv)
    stem = Path(filename).stem
    mod_globals = getattr(draw, "__globals__", {})
    eff_schema = schema if schema is not None else mod_globals.get("DATA_SCHEMA")
    eff_default = default_data_fn if default_data_fn is not None else mod_globals.get("default_data")

    if args.schema:
        print(io.format_schema(stem, eff_schema or {}))
        return

    if args.dump_data is not None:
        if not callable(eff_default):
            raise SystemExit(f"Template {stem} does not define default_data()")
        out_path = None if args.dump_data == "-" else Path(args.dump_data)
        text = io.save_data(eff_default(), path=out_path)
        if out_path is None:
            print(text)
        else:
            print("wrote", out_path)
        return

    plt.switch_backend("Agg")
    out_stem = args.name or stem
    stats = render(
        draw,
        out_stem,
        args.theme,
        args.out_dir,
        args.venue,
        args.audit,
        args.svg,
        font=args.font,
        style=args.style,
        data=args.data,
        print_sim=args.print_sim,
    )
    for label, value in stats.items():
        print(label, value)
