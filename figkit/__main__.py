"""Unified CLI entry point for figkit (`python -m figkit ...`)."""
from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
import sys

from . import io, registry, style


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="figkit",
        description="Unified CLI for research-figures templates, schemas, data adapters, and QA.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = sub.add_parser("list", help="List available figure templates (t0-t60)")
    p_list.add_argument("--family", type=str, default=None, help="Filter by chart family name")

    # schema
    p_schema = sub.add_parser("schema", help="Show the DATA_SCHEMA of a template")
    p_schema.add_argument("template", help="Template id or stem (e.g. t18, 18, t18_orthogonal_slices)")

    # dump-data
    p_dump = sub.add_parser("dump-data", help="Export a template's default dataset as JSON")
    p_dump.add_argument("template", help="Template id or stem")
    p_dump.add_argument("-o", "--output", type=Path, default=None, help="Write JSON to file instead of stdout")

    # render
    theme_choices = tuple(style.THEMES) + tuple(
        f"{s}_{t}" for s in style.STYLES for t in style.THEMES
    )
    p_ren = sub.add_parser("render", help="Render a template with default or custom data")
    p_ren.add_argument("template", help="Template id or stem (e.g. t18, t41, t51)")
    p_ren.add_argument("--data", type=Path, default=None, help="Path to .json, .npz, .csv, or .tsv input data")
    p_ren.add_argument("--style", choices=style.STYLES, default="classic", help="Style family (classic|modern)")
    p_ren.add_argument("--theme", choices=theme_choices, default="warm", help="Background palette (default: warm)")
    p_ren.add_argument("--font", type=str.lower, choices=("cm", "times"), default="cm", help="Font family")
    p_ren.add_argument("--venue", type=str.lower, choices=tuple(style.VENUE_W), default=None, help="Target venue width")
    p_ren.add_argument("--out-dir", type=Path, default=Path("figs"), help="Output directory (default: ./figs)")
    p_ren.add_argument("--name", type=str, default=None, help="Override output filename stem")
    p_ren.add_argument("--svg", action=argparse.BooleanOptionalAction, default=True,
                       help="Save editable SVG alongside PNG and PDF (default: enabled)")
    p_ren.add_argument("--audit", action="store_true", help="Run strict dual-engine QA + WCAG AA check")
    p_ren.add_argument("--print-sim", action="store_true", help="Also render 150 DPI print-size PNG")

    # gallery
    p_gal = sub.add_parser("gallery", help="Render all templates and build contact sheet(s)")
    p_gal.add_argument("--style", choices=style.STYLES, default="classic", help="Style family (classic|modern)")
    p_gal.add_argument("--theme", choices=tuple(style.THEMES), default=None, help="Single theme to render")
    p_gal.add_argument("--all-themes", action="store_true", help="Render every theme into subdirectories")
    p_gal.add_argument("--font", type=str.lower, choices=("cm", "times"), default="cm", help="Font family")
    p_gal.add_argument("--venue", type=str.lower, choices=tuple(style.VENUE_W), default=None, help="Target venue")
    p_gal.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    p_gal.add_argument("--svg", action=argparse.BooleanOptionalAction, default=True,
                       help="Save editable SVG alongside PNG and PDF")
    p_gal.add_argument("--audit", action="store_true", help="Fail if any figure fails QA")

    return parser


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "list":
            rows = registry.list_templates(family=args.family)
            if not rows:
                print("No templates found.")
                return 0
            w_id = max(len("ID"), *(len(r["id"]) for r in rows))
            w_fam = max(len("Family"), *(len(r["family"]) for r in rows))
            w_stem = max(len("Stem"), *(len(r["stem"]) for r in rows))
            print(f"{'ID':<{w_id}}  {'Family':<{w_fam}}  {'Stem':<{w_stem}}  Title")
            print(f"{'-' * w_id}  {'-' * w_fam}  {'-' * w_stem}  {'-' * 36}")
            for r in rows:
                print(f"{r['id']:<{w_id}}  {r['family']:<{w_fam}}  {r['stem']:<{w_stem}}  {r['title']}")
            return 0

        if args.command == "schema":
            entry = registry._resolve_entry(args.template)
            schema = registry.template_schema(args.template)
            print(io.format_schema(entry["stem"], schema))
            return 0

        if args.command == "dump-data":
            text = registry.dump_template_data(args.template, path=args.output)
            if args.output is None:
                print(text)
            else:
                print(f"wrote {args.output}")
            return 0

        if args.command == "render":
            res = registry.render_template(
                args.template,
                data=args.data,
                theme=args.theme,
                style=args.style,
                font=args.font,
                venue=args.venue,
                out_dir=args.out_dir,
                stem=args.name,
                svg=args.svg,
                audit=args.audit,
                print_sim=args.print_sim,
            )
            print(f"rendered {res['template']} ({res['style']}/{res['theme']}) -> {res['paths']['png']}")
            for k, v in (res.get("stats") or {}).items():
                print(f"  {k}: {v}")
            return 0

        if args.command == "gallery":
            root_str = str(registry.REPO_ROOT)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            make_gallery = import_module("templates.make_gallery")
            gal_argv: list[str] = []
            if args.style:
                gal_argv.extend(["--style", args.style])
            if args.all_themes:
                gal_argv.append("--all-themes")
            elif args.theme:
                gal_argv.extend(["--theme", args.theme])
            if args.font:
                gal_argv.extend(["--font", args.font])
            if args.venue:
                gal_argv.extend(["--venue", args.venue])
            if args.out_dir is not None:
                gal_argv.extend(["--out-dir", str(args.out_dir)])
            gal_argv.append("--svg" if args.svg else "--no-svg")
            if args.audit:
                gal_argv.append("--audit")
            make_gallery.main(gal_argv)
            return 0

    except (KeyError, FileNotFoundError, ValueError, TypeError, AssertionError, AttributeError) as exc:
        print(f"figkit error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
