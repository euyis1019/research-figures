"""T56 · Atomic horizontal stacked component count bars.
Single-concept template wrapping figkit.charts.component_bars(): horizontal stacked count bars
comparing row totals and internal component breakdowns on a single shared count scale, with
automatic interior WCAG-AA labels and repelled leader callouts for narrow slices."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "labels": {"type": "list[str]", "required": True, "desc": "Row labels (outcome categories)"},
    "components": {"type": "matrix", "required": True, "desc": "2D nonnegative count matrix of shape (n_rows, n_components)"},
    "comp_labels": {"type": "list[str]", "required": False, "desc": "Legend labels matching columns of components"},
    "colors": {"type": "list[str]", "required": False, "desc": "Optional custom hex/color list matching columns"},
    "show_totals": {"type": "bool", "required": False, "desc": "Display aligned row totals (default True)"},
    "decimals": {"type": "int", "required": False, "desc": "Decimal places for count labels (default 0)"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T56."""
    return {
        "labels": ["Rescued", "Damaged"],
        "comp_labels": ["New target", "More support", "Lost rank", "Less support"],
        "components": [
            [3216.0, 1104.0, 0.0, 0.0],
            [0.0, 0.0, 2676.0, 84.0],
        ],
        "colors": None,
        "show_totals": True,
        "decimals": 0,
        "xlabel": "Number of evaluated items",
        "title": "Stacked component counts and outcome totals",
    }


def _csv_to_data(path) -> dict:
    mat = io.load_csv_matrix(path)
    return {
        "labels": mat["row_labels"],
        "comp_labels": mat["col_labels"],
        "components": mat["values"],
        "colors": None,
    }


def _normalize(d: dict) -> dict:
    labels = [str(v) for v in d.get("labels", [])]
    arr = np.asarray(d.get("components", []), dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"components must be a non-empty 2D matrix, got shape {arr.shape}")
    if len(labels) != arr.shape[0]:
        raise ValueError(f"labels length ({len(labels)}) must match components rows ({arr.shape[0]})")
    if not np.isfinite(arr).all() or bool((arr < 0).any()):
        raise ValueError("components must contain finite nonnegative values")
    if d.get("comp_labels") is not None and len(d["comp_labels"]) != arr.shape[1]:
        raise ValueError(f"comp_labels length ({len(d['comp_labels'])}) must match components cols ({arr.shape[1]})")
    if d.get("colors") is not None and len(d["colors"]) < arr.shape[1]:
        raise ValueError(f"colors length ({len(d['colors'])}) must cover components cols ({arr.shape[1]})")
    decimals = int(d.get("decimals", 0))
    if decimals < 0:
        raise ValueError("decimals must be nonnegative")
    d["labels"] = labels
    d["components"] = arr.tolist()
    d["decimals"] = decimals
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T56 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "comp_labels" in raw and len(raw["comp_labels"]) != len(default_data()["comp_labels"]):
            raw.setdefault("colors", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Horizontal stacked count bars comparing row totals and component breakdowns."""
    d = adapt_data(data)

    fig, ax = plt.subplots(figsize=style.figsize(2.40))
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.22, top=0.86)

    res = charts.component_bars(
        ax,
        d["labels"],
        d["components"],
        comp_labels=d.get("comp_labels"),
        colors=d.get("colors"),
        show_totals=bool(d.get("show_totals", True)),
        decimals=int(d.get("decimals", 0)),
        xlabel=d.get("xlabel", "Number of evaluated items"),
        fontsize=7.6,
    )
    ax.set_title(d.get("title", "Stacked component counts and outcome totals"), pad=6)

    stats = {
        f"total_{lbl}": style.r_half(float(tot), int(d.get("decimals", 0)))
        for lbl, tot in zip(d["labels"], res["totals"])
    }
    stats["n_outside_labels"] = len(res["outside"])
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
