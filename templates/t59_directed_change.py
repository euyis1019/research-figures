"""T59 · Atomic directed before-to-after displacement arrows.
Single-concept template wrapping figkit.charts.directed_change(): vertical before->after
displacement tracks with directional arrowheads, endpoint value readouts, and signed delta
annotations on a unified metric axis."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "labels": {"type": "list[str]", "required": True, "desc": "Category labels along the x-axis"},
    "before": {"type": "list[float]", "required": True, "desc": "Starting (before) metric values"},
    "after": {"type": "list[float]", "required": True, "desc": "Ending (after) metric values"},
    "names": {"type": "list[str]", "required": False, "shape": (2,), "desc": "Legend names for [before, after] endpoints"},
    "colors": {"type": "list[str]", "required": False, "shape": (2,), "desc": "Optional [increase_color, decrease_color] pair"},
    "bounds": {"type": "list[float]", "required": False, "shape": (2,), "desc": "Optional [lo, hi] axis scale bounds"},
    "sample_sizes": {"type": "list[int]", "required": False, "desc": "Optional positive sample counts n shown below labels"},
    "fmt_nd": {"type": "int", "required": False, "desc": "Decimal digits for endpoint and delta labels (default 1)"},
    "suffix": {"type": "str", "required": False, "desc": "Unit suffix for signed delta labels (default ' pp')"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T59."""
    return {
        "labels": ["Tracking", "Reasoning", "Recall", "Retrieval"],
        "before": [38.4, 26.3, 71.4, 57.1],
        "after": [92.5, 35.1, 44.6, 86.2],
        "names": ["Early direction", "Late direction"],
        "colors": None,
        "bounds": None,
        "sample_sizes": None,
        "fmt_nd": 1,
        "suffix": " pp",
        "xlabel": "",
        "ylabel": "Accuracy (%)",
        "title": "Directed before-to-after intervention shifts",
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 3:
        raise ValueError(f"T59 CSV requires label, before, and after columns, got {names}")
    l_key = next((k for k in ("label", "task", "category", "name") if k in cols), names[0])
    rem = [k for k in names if k != l_key and k not in ("n", "sample_size", "count")]
    b_key = next((k for k in ("before", "pre", "early", "start") if k in cols), rem[0])
    a_key = next((k for k in ("after", "post", "late", "end") if k in cols), next(k for k in rem if k != b_key))
    n_key = next((k for k in ("n", "sample_size", "count") if k in cols), None)
    return {
        "labels": [str(v) for v in cols[l_key]],
        "before": [float(v) for v in cols[b_key]],
        "after": [float(v) for v in cols[a_key]],
        "names": [b_key.capitalize(), a_key.capitalize()],
        "sample_sizes": [int(round(float(v))) for v in cols[n_key]] if n_key is not None else None,
        "bounds": None,
    }


def _normalize(d: dict) -> dict:
    labels = [str(v) for v in d.get("labels", [])]
    n = len(labels)
    if n < 1:
        raise ValueError("labels must be non-empty")
    bef = np.asarray(d.get("before", []), dtype=float)
    aft = np.asarray(d.get("after", []), dtype=float)
    if bef.shape != (n,) or aft.shape != (n,) or not (np.isfinite(bef).all() and np.isfinite(aft).all()):
        raise ValueError(f"before ({bef.shape}) and after ({aft.shape}) must be finite and match labels ({n})")
    if d.get("names") is not None:
        if len(d["names"]) != 2:
            raise ValueError("names must contain exactly 2 endpoint strings")
        d["names"] = [str(v) for v in d["names"]]
    if d.get("colors") is not None and len(d["colors"]) != 2:
        raise ValueError("colors must be a 2-element [increase, decrease] color list")
    if d.get("bounds") is not None:
        lo, hi = float(d["bounds"][0]), float(d["bounds"][1])
        if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
            raise ValueError("bounds must be finite [lo, hi] with hi > lo")
        if np.any((bef < lo) | (bef > hi) | (aft < lo) | (aft > hi)):
            raise ValueError("bounds must enclose every before and after value")
        d["bounds"] = [lo, hi]
    if d.get("sample_sizes") is not None:
        ns = np.asarray(d["sample_sizes"], dtype=float)
        if ns.shape != (n,) or not np.all(np.isfinite(ns) & (ns > 0) & (ns == np.floor(ns))):
            raise ValueError(f"sample_sizes must be {n} positive integers")
        d["sample_sizes"] = [int(v) for v in ns]
    fmt_nd = int(d.get("fmt_nd", 1))
    if fmt_nd < 0:
        raise ValueError("fmt_nd must be nonnegative")
    d["labels"] = labels
    d["before"] = [float(v) for v in bef]
    d["after"] = [float(v) for v in aft]
    d["fmt_nd"] = fmt_nd
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T59 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "labels" in raw and len(raw["labels"]) != len(default_data()["labels"]):
            raw.setdefault("sample_sizes", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Directed vertical before->after displacement arrows with signed delta readouts."""
    d = adapt_data(data)

    fig, ax = plt.subplots(figsize=style.figsize(2.85))
    fig.subplots_adjust(left=0.11, right=0.94, bottom=0.17, top=0.88)

    bounds = tuple(d["bounds"]) if d.get("bounds") is not None else None
    names = tuple(d.get("names") or ("Before", "After"))
    res = charts.directed_change(
        ax,
        d["labels"],
        d["before"],
        d["after"],
        colors=d.get("colors"),
        bounds=bounds,
        names=names,
        xlabel=d.get("xlabel", ""),
        ylabel=d.get("ylabel", "Accuracy (%)"),
        fmt_nd=int(d.get("fmt_nd", 1)),
        suffix=d.get("suffix", " pp"),
        sample_sizes=d.get("sample_sizes"),
        fontsize=7.6,
    )
    ax.set_title(d.get("title", "Directed before-to-after intervention shifts"), pad=6)

    deltas = res["deltas"]
    stats = {
        "increased": int(res["increased"]),
        "decreased": int(res["decreased"]),
        "max_gain": style.r_half(float(np.max(deltas)), 2),
        "max_drop": style.r_half(float(np.min(deltas)), 2),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
