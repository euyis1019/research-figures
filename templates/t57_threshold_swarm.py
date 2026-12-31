"""T57 · Atomic threshold-referenced exact beeswarm plot.
Single-concept template wrapping figkit.charts.threshold_swarm(): 1D tangent-packed vertical
beeswarm preserving exact x-values against a vertical threshold line with above-threshold
proportion callout and optional per-group mean ticks."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "values": {"type": "list[float]", "required": True, "desc": "1D finite observation values plotted along x"},
    "groups": {"type": "list[str]", "required": False, "desc": "Optional per-observation group labels"},
    "threshold": {"type": "float", "required": False, "desc": "Vertical reference threshold x-value (default 80.0)"},
    "threshold_label": {"type": "str", "required": False, "desc": "Callout prefix at the threshold line"},
    "colors": {"type": "list[str]", "required": False, "desc": "Optional per-group color list"},
    "percent": {"type": "bool", "required": False, "desc": "Format x-axis and threshold as percentages (default True)"},
    "xlim": {"type": "list[float]", "required": False, "shape": (2,), "desc": "Optional [xmin, xmax] enclosing all points and threshold"},
    "show_means": {"type": "bool", "required": False, "desc": "Display per-group mean in y-axis labels (default True)"},
    "show_proportion": {"type": "bool", "required": False, "desc": "Append above-threshold count/share to threshold callout"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T57."""
    small = [45.0, 62.0, 73.0, 79.5, 80.0, 80.2, 81.0, 82.0, 82.1, 83.0, 85.5, 88.0, 92.0, 94.0]
    large = [
        67.0, 74.0, 77.0, 82.0, 84.0, 86.0, 86.2, 87.0, 88.5, 89.0, 89.0,
        89.4, 89.8, 90.2, 91.0, 92.0, 92.4, 93.0, 94.6, 97.0, 99.0,
    ]
    return {
        "values": small + large,
        "groups": ["Small"] * len(small) + ["Large"] * len(large),
        "threshold": 80.0,
        "threshold_label": "Target",
        "colors": None,
        "percent": True,
        "xlim": [39.0, 101.0],
        "show_means": True,
        "show_proportion": True,
        "xlabel": "Retention accuracy (%)",
        "title": "Threshold-referenced exact beeswarm by model scale",
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if not names:
        raise ValueError("T57 CSV is empty")
    if len(names) == 1:
        return {"values": [float(v) for v in cols[names[0]]], "groups": None, "xlim": None}
    g_key = next((k for k in ("group", "scale", "method", "category", "label") if k in cols), names[0])
    v_key = next((k for k in ("value", "score", "retention", "acc", "x") if k in cols and k != g_key),
                 next(k for k in names if k != g_key))
    return {
        "values": [float(v) for v in cols[v_key]],
        "groups": [str(v) for v in cols[g_key]],
        "colors": None,
        "xlim": None,
    }


def _normalize(d: dict) -> dict:
    vals = np.asarray(d.get("values", []), dtype=float)
    if vals.ndim != 1 or vals.size < 1 or not np.isfinite(vals).all():
        raise ValueError("values must be a non-empty 1D list of finite numbers")
    thr = float(d.get("threshold", 80.0))
    if not np.isfinite(thr):
        raise ValueError("threshold must be finite")
    if d.get("groups") is not None:
        grps = [str(g) for g in d["groups"]]
        if len(grps) != vals.size or any(not g.strip() for g in grps):
            raise ValueError(f"groups must contain {vals.size} non-empty labels matching values")
        d["groups"] = grps
    if d.get("xlim") is not None:
        xl = [float(v) for v in d["xlim"]]
        lo_v, hi_v = min(float(vals.min()), thr), max(float(vals.max()), thr)
        if len(xl) != 2 or not all(np.isfinite(xl)) or xl[0] >= xl[1] or xl[0] > lo_v or xl[1] < hi_v:
            raise ValueError("xlim must be [xmin, xmax] enclosing every observation and threshold")
        d["xlim"] = xl
    d["values"] = [float(v) for v in vals]
    d["threshold"] = thr
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T57 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "values" in raw and len(raw["values"]) != len(default_data()["values"]):
            raw.setdefault("groups", None)
            raw.setdefault("xlim", None)
        elif ("values" in raw or "threshold" in raw) and "xlim" not in raw:
            raw["xlim"] = None
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Exact-x vertical-dodged beeswarm referenced to a vertical threshold line."""
    d = adapt_data(data)

    fig, ax = plt.subplots(figsize=style.figsize(2.65))
    fig.subplots_adjust(left=0.16, right=0.96, bottom=0.20, top=0.87)

    xlim = tuple(d["xlim"]) if d.get("xlim") is not None else None
    res = charts.threshold_swarm(
        ax,
        d["values"],
        groups=d.get("groups"),
        threshold=float(d.get("threshold", 80.0)),
        threshold_label=d.get("threshold_label", "Target"),
        colors=d.get("colors"),
        percent=bool(d.get("percent", True)),
        xlim=xlim,
        show_means=bool(d.get("show_means", True)),
        show_proportion=bool(d.get("show_proportion", True)),
        xlabel=d.get("xlabel", "Retention accuracy (%)"),
        fontsize=7.4,
    )
    ax.set_title(d.get("title", "Threshold-referenced exact beeswarm by model scale"), pad=6)

    stats = {
        "n_total": int(sum(res["counts"])),
        "proportion_above": style.r_half(float(res["proportion_above"]), 3),
    }
    for name, mean in zip(res["groups"], res["means"]):
        stats[f"mean_{name}"] = style.r_half(float(mean), 2)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
