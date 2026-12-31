"""T46 · Atomic print-safe hatched cumulative area timeline with milestone events.
Single-concept template wrapping figkit.charts.stacked_area(): stacked cumulative trend curves
with grayscale-safe hatch channels and staggered downward milestone callout arrows."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "x": {"type": "list[float]", "required": True, "desc": "Ordered x-axis coordinates (e.g. years or steps)"},
    "x_labels": {"type": "list[str]", "required": False, "desc": "Optional string tick labels aligned with x"},
    "series": {"type": "matrix", "required": True, "desc": "2D non-negative matrix (n_series x len(x))"},
    "labels": {"type": "list[str]", "required": True, "desc": "Legend label per stacked band"},
    "hatches": {"type": "list[str]", "required": False, "desc": "Optional hatch pattern per band"},
    "events": {"type": "list", "required": False, "non_empty": False, "desc": "Milestone entries [x, label, tier]"},
    "normalize": {"type": "bool", "required": False, "desc": "Normalize bands to 100% share (default: False)"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "title": {"type": "str", "required": False, "desc": "Panel title"},
}


def default_data() -> dict:
    return {
        "x": [2019.0, 2020.0, 2021.0, 2022.0, 2023.0, 2024.0, 2025.0],
        "x_labels": ["2019", "2020", "2021", "2022", "2023", "2024", "2025"],
        "series": [
            [8.0, 14.0, 22.0, 34.0, 52.0, 74.0, 96.0],
            [2.0, 5.0, 11.0, 21.0, 38.0, 64.0, 92.0],
            [1.0, 2.0, 4.0, 9.0, 18.0, 36.0, 62.0],
        ],
        "labels": ["Benchmark eval", "Alignment methods", "Clinical / prod"],
        "hatches": ["", "///", "..."],
        "events": [
            [2021.6, "Scaling laws", 0],
            [2023.1, "RLHF", 1],
            [2024.5, "Reasoning", 0],
        ],
        "normalize": False,
        "xlabel": "publication year",
        "ylabel": "cumulative studies",
        "title": "Cumulative literature growth and field milestones",
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    keys = list(cols)
    if len(keys) < 2:
        raise ValueError(f"Stacked area CSV needs >=2 columns (x + >=1 series); got {keys}")
    xk = keys[0]
    series_keys = keys[1:]
    x_raw = cols[xk]
    try:
        x_vals = [float(v) for v in x_raw]
        x_labs = [str(int(v)) if float(v).is_integer() else str(v) for v in x_vals]
    except ValueError:
        x_vals = list(range(len(x_raw)))
        x_labs = [str(v) for v in x_raw]
    return {
        "x": x_vals,
        "x_labels": x_labs,
        "labels": series_keys,
        "series": [[float(v) for v in cols[k]] for k in series_keys],
        "events": [],
    }


def _normalize(d: dict) -> dict:
    xs = np.asarray(d["x"], dtype=float)
    ser = np.asarray(d["series"], dtype=float)
    if len(xs) < 2:
        raise ValueError("x must contain at least 2 points")
    if ser.ndim != 2 or ser.shape != (len(d["labels"]), len(xs)):
        raise ValueError(
            f"series shape {ser.shape} must equal (len(labels)={len(d['labels'])}, len(x)={len(xs)})"
        )
    if np.any(ser < 0):
        raise ValueError("series values must be non-negative")
    if d.get("x_labels") is not None and len(d["x_labels"]) != len(xs):
        raise ValueError(f"x_labels length ({len(d['x_labels'])}) must match x ({len(xs)})")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Print-safe hatched cumulative area timeline with staggered milestone callouts."""
    d = adapt_data(data)
    years = np.asarray(d["x"], dtype=float)
    series = np.asarray(d["series"], dtype=float)
    labels = list(d["labels"])
    n_ser = len(labels)

    color_cycle = [style.BLUES[2], style.TEAL, style.PALE_ORANGE, style.PURPLE, style.GOLD]
    colors = [color_cycle[i % len(color_cycle)] for i in range(n_ser)]
    default_hatches = ["", "///", "...", "xxx", "\\\\\\"]
    raw_h = d.get("hatches") or default_hatches
    hatches = [raw_h[i % len(raw_h)] for i in range(n_ser)]
    events = [tuple(ev) for ev in (d.get("events") or [])]

    fig, ax = plt.subplots(figsize=style.figsize(2.85))
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.19, top=0.87)

    res = charts.stacked_area(
        ax,
        years,
        series,
        labels,
        colors=colors,
        hatches=hatches,
        normalize=bool(d.get("normalize", False)),
        baseline="zero",
        events=events if events else None,
        direct_labels=False,
        alpha=0.88,
        fontsize=6.8,
    )
    ax.set_xticks(years)
    x_labs = d.get("x_labels") or [str(int(y)) if float(y).is_integer() else str(y) for y in years]
    ax.set_xticklabels(x_labs)
    ax.set_xlabel(d["xlabel"])
    ax.set_ylabel(d["ylabel"])
    ax.set_title(d["title"])
    ax.legend(loc="upper left", fontsize=6.9, handlelength=1.4)

    stats = {
        "total_2019": float(res["totals"][0]),
        "total_2025": float(res["totals"][-1]),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
