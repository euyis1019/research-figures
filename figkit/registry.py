"""Template discovery, schema inspection, and one-line Python render API for figkit (v0.8)."""
from __future__ import annotations

import ast
from importlib import import_module
import inspect
from pathlib import Path
import sys

import matplotlib.pyplot as plt

from . import io, style as _style

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = REPO_ROOT / "templates"

_TEMPLATE_FAMILIES = {
    "t0": "starter",
    "t1": "curves",
    "t2": "curves",
    "t3": "matrix",
    "t4": "comparison",
    "t5": "bars",
    "t6": "bars",
    "t7": "curves",
    "t8": "curves",
    "t9": "bars",
    "t10": "curves",
    "t11": "curves",
    "t12": "bars",
    "t13": "matrix",
    "t14": "curves",
    "t15": "matrix",
    "t16": "bars",
    "t17": "curves",
    "t18": "landscape",
    "t19": "landscape",
    "t20": "landscape",
    "t21": "schematic",
    "t22": "comparison",
    "t23": "comparison",
    "t24": "curves",
    "t25": "composition",
    "t26": "curves",
    "t27": "comparison",
    "t28": "composition",
    "t29": "evolution",
    "t30": "comparison",
    "t31": "distribution",
    "t32": "comparison",
    "t33": "comparison",
    "t34": "comparison",
    "t35": "bars",
    "t36": "composition",
    "t37": "diagnostics",
    "t38": "diagnostics",
    "t39": "matrix",
    "t40": "schematic",
    "t41": "matrix",
    "t42": "matrix",
    "t43": "diagnostics",
    "t44": "bars",
    "t45": "distribution",
    "t46": "composition",
    "t47": "curves",
    "t48": "evolution",
    "t49": "schematic",
    "t50": "schematic",
    "t51": "evolution",
    "t52": "distribution",
    "t53": "schematic",
    "t54": "matrix",
    "t55": "curves",
    "t56": "bars",
    "t57": "distribution",
    "t58": "bars",
    "t59": "comparison",
    "t60": "diagnostics",
}


def _extract_title(path: Path) -> str:
    """Read the first line of a template's module docstring without importing it."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        doc = ast.get_docstring(tree) or ""
        first = doc.splitlines()[0].strip() if doc else ""
        if "·" in first:
            first = first.split("·", 1)[1].strip()
        return first or path.stem.split("_", 1)[1].replace("_", " ").capitalize()
    except Exception:
        return path.stem.split("_", 1)[1].replace("_", " ").capitalize()


def _template_index(path: Path) -> int:
    head = path.stem.split("_", 1)[0]
    return int(head[1:])


def list_templates(*, family: str | None = None) -> list[dict]:
    """Discover all `t0`–`t60` templates in numerical order, optionally filtered by family."""
    if not TEMPLATES_DIR.is_dir():
        return []
    scripts = sorted(TEMPLATES_DIR.glob("t[0-9]*_*.py"), key=_template_index)
    out = []
    fam_filter = family.strip().lower() if family else None
    for p in scripts:
        tid = p.stem.split("_", 1)[0].lower()
        fam = _TEMPLATE_FAMILIES.get(tid, "other")
        if fam_filter is not None and fam != fam_filter:
            continue
        out.append(dict(
            id=tid,
            stem=p.stem,
            path=str(p),
            title=_extract_title(p),
            family=fam,
        ))
    return out


def _resolve_entry(name: str) -> dict:
    key = str(name).strip().removesuffix(".py").lower()
    if key.isdigit():
        key = f"t{key}"
    entries = list_templates()
    for entry in entries:
        if entry["id"] == key or entry["stem"].lower() == key:
            return entry
    raise KeyError(
        f"Unknown template {name!r}; expected e.g. 't14', '14', or 't14_dumbbell_matrix'"
    )


def get_template(name: str):
    """Dynamically import and return a template module by id ('t14', 'T14', '14') or stem."""
    entry = _resolve_entry(name)
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return import_module(f"templates.{entry['stem']}")


def template_schema(name: str) -> dict:
    """Return a copy of a template's `DATA_SCHEMA` dict (or `{}` if none declared)."""
    mod = get_template(name)
    return dict(getattr(mod, "DATA_SCHEMA", {}))


def template_default_data(name: str) -> dict:
    """Return a template's default dataset dict via `default_data()` (or `{}` if none declared)."""
    mod = get_template(name)
    fn = getattr(mod, "default_data", None)
    return fn() if callable(fn) else {}


def dump_template_data(name: str, path: str | Path | None = None) -> str:
    """Serialize a template's default dataset as JSON (and optionally write to `path`)."""
    return io.save_data(template_default_data(name), path=path)


def _call_draw(draw_fn, data=None):
    sig = inspect.signature(draw_fn)
    params = sig.parameters
    accepts_data = "data" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_data:
        return draw_fn(data=data)
    if data is not None:
        raise TypeError(
            f"Template draw() function {draw_fn.__qualname__} does not accept a `data` argument"
        )
    return draw_fn()


def render_template(
    name: str,
    *,
    data=None,
    theme: str = "warm",
    style: str = "classic",
    font: str = "cm",
    venue: str | None = None,
    out_dir: str | Path = "figs",
    stem: str | None = None,
    svg: bool = True,
    audit: bool = False,
    print_sim: bool = False,
    check_wcag: bool | float | None = None,
    strict: bool | None = None,
) -> dict:
    """Render any registered template (`t0`–`t50`) in one Python call and return paths + QA report."""
    entry = _resolve_entry(name)
    mod = get_template(name)
    draw_fn = getattr(mod, "draw", None)
    if not callable(draw_fn):
        raise AttributeError(f"Template {entry['stem']!r} does not expose a callable `draw()` function")

    plt.switch_backend("Agg")
    applied = _style.apply(theme, venue=venue, font=font, style=None if "_" in str(theme) else style)
    out_stem = stem or getattr(mod, "STEM", None) or entry["stem"]
    out_path = Path(out_dir)

    fig, stats = _call_draw(draw_fn, data=data)
    eff_wcag = audit if check_wcag is None else check_wcag
    eff_strict = audit if strict is None else strict
    report = _style.save(
        fig,
        out_stem,
        str(out_path),
        svg=svg,
        venue=venue,
        audit=audit,
        print_sim=print_sim,
        check_wcag=eff_wcag,
        strict=eff_strict,
        close=True,
    )
    if report is not None and isinstance(stats, dict):
        stats["audit_pass"] = report["PASS"]

    paths = {
        "png": str(out_path / f"{out_stem}.png"),
        "pdf": str(out_path / f"{out_stem}.pdf"),
    }
    if svg:
        paths["svg"] = str(out_path / f"{out_stem}.svg")
    if report and report.get("print_sim_path"):
        paths["print_sim"] = str(report["print_sim_path"])

    return dict(
        template=entry["stem"],
        stem=out_stem,
        style=applied["style"],
        theme=applied["name"],
        font=font,
        venue=venue,
        paths=paths,
        stats=stats,
        audit=report,
    )


__all__ = [
    "TEMPLATES_DIR",
    "list_templates",
    "get_template",
    "template_schema",
    "template_default_data",
    "dump_template_data",
    "render_template",
]
