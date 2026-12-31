"""T54 · Atomic paired horizontal bar small-multiples matrix.
Single-concept template wrapping figkit.charts.paired_bar_matrix(): model x task grid where
each cell stacks an upper thin neutral bar and lower colored bar on a shared 0-100% scale
with threshold dotted rule, row group shading, exception delta callouts, and isolated ref row."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "rows": {"type": "list[str]", "required": True, "desc": "Unique row labels (models)"},
    "cols": {"type": "list[str]", "required": True, "desc": "Unique column labels (tasks/benchmarks)"},
    "upper_vals": {"type": "matrix", "required": True, "desc": "2D (n_rows, n_cols) upper thin-bar values in [0, 100] (or [0, 1])"},
    "lower_vals": {"type": "matrix", "required": True, "desc": "2D (n_rows, n_cols) lower thick-bar values in [0, 100] (or [0, 1])"},
    "groups": {"type": "list[str]", "required": False, "desc": "Optional per-row group label for alternating row shading"},
    "ref_rows": {"type": "list[str]", "required": False, "non_empty": False, "desc": "Optional row labels isolated at bottom with hollow bars"},
    "upper_label": {"type": "str", "required": False, "desc": "Legend label for upper thin bar"},
    "lower_label": {"type": "str", "required": False, "desc": "Legend label for lower colored bar"},
    "threshold": {"type": "float", "required": False, "desc": "Vertical dotted reference cutoff (default 50.0)"},
    "show_delta": {"type": "any", "required": False, "desc": "False, True, or 'exceptions' for right-side Delta (pp) readout"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
    "colors": {"type": "list[str]", "required": False, "desc": "Optional per-column hex color list"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T54."""
    return {
        "rows": ["A-1B", "B-2B", "C-4B", "D-7B", "E-14B", "F-32B", "M-3B", "M-16B", "M-35B", "Ref."],
        "cols": ["Tracking", "Reasoning", "Recall"],
        "upper_vals": [
            [8.0, 11.0, 16.0],
            [5.0, 18.0, 10.0],
            [3.0, 8.0, 24.0],
            [17.0, 13.0, 36.0],
            [21.0, 22.0, 19.0],
            [12.0, 34.0, 47.0],
            [9.0, 16.0, 25.0],
            [18.0, 14.0, 41.0],
            [7.0, 21.0, 38.0],
            [15.0, 10.0, 22.0],
        ],
        "lower_vals": [
            [54.0, 39.0, 51.0],
            [37.0, 68.0, 55.0],
            [79.0, 74.0, 64.0],
            [83.0, 71.0, 33.0],
            [48.0, 86.0, 69.0],
            [55.0, 59.0, 46.0],
            [74.0, 88.0, 52.0],
            [81.0, 65.0, 63.0],
            [92.0, 70.0, 58.0],
            [82.0, 47.0, 61.0],
        ],
        "groups": ["Small", "Small", "Small", "Large", "Large", "Large", "MoE", "MoE", "MoE", "Ref."],
        "ref_rows": ["Ref."],
        "upper_label": "State change",
        "lower_label": "Score change",
        "threshold": 50.0,
        "show_delta": "exceptions",
        "xlabel": r"Item-specific share (%)     $\Delta$ shown when score does not exceed state",
        "title": "Paired item-specific shares across models and tasks",
        "colors": None,
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if all(k in cols for k in ("row", "col", "upper", "lower")):
        row_order = list(dict.fromkeys(str(v) for v in cols["row"]))
        col_order = list(dict.fromkeys(str(v) for v in cols["col"]))
        u_mat = np.zeros((len(row_order), len(col_order)), dtype=float)
        l_mat = np.zeros((len(row_order), len(col_order)), dtype=float)
        g_map = {}
        refs = []
        r_idx = {r: i for i, r in enumerate(row_order)}
        c_idx = {c: j for j, c in enumerate(col_order)}
        has_g = "group" in cols
        has_ref = "is_ref" in cols
        for idx in range(len(cols["row"])):
            r = str(cols["row"][idx])
            c = str(cols["col"][idx])
            u_mat[r_idx[r], c_idx[c]] = float(cols["upper"][idx])
            l_mat[r_idx[r], c_idx[c]] = float(cols["lower"][idx])
            if has_g:
                g_map[r] = str(cols["group"][idx])
            if has_ref and str(cols["is_ref"][idx]).strip().lower() in ("1", "true", "yes"):
                if r not in refs:
                    refs.append(r)
        return {
            "rows": row_order,
            "cols": col_order,
            "upper_vals": u_mat.tolist(),
            "lower_vals": l_mat.tolist(),
            "groups": [g_map.get(r, "Main") for r in row_order] if has_g else None,
            "ref_rows": refs,
            "colors": None,
        }

    # Wide fallback: row column + <task>_upper / <task>_lower pairs
    r_key = next((k for k in ("row", "model", "label", "name") if k in cols), names[0])
    rows = [str(v) for v in cols[r_key]]
    tasks = []
    for k in names:
        if k.endswith("_upper") and (k[:-6] + "_lower") in cols:
            tasks.append(k[:-6])
    if not tasks:
        raise ValueError(
            f"T54 CSV expects tidy (row, col, upper, lower) or wide (row, <task>_upper, <task>_lower), got {names}"
        )
    u_mat = np.column_stack([[float(v) for v in cols[t + "_upper"]] for t in tasks])
    l_mat = np.column_stack([[float(v) for v in cols[t + "_lower"]] for t in tasks])
    return {
        "rows": rows,
        "cols": tasks,
        "upper_vals": u_mat.tolist(),
        "lower_vals": l_mat.tolist(),
        "groups": [str(v) for v in cols["group"]] if "group" in cols else None,
        "ref_rows": [],
        "colors": None,
    }


def _normalize(d: dict) -> dict:
    rows = [str(v) for v in d.get("rows", [])]
    cols = [str(v) for v in d.get("cols", [])]
    if not rows or len(set(rows)) != len(rows) or any(not r.strip() for r in rows):
        raise ValueError("rows must be unique non-empty strings")
    if not cols or len(set(cols)) != len(cols) or any(not c.strip() for c in cols):
        raise ValueError("cols must be unique non-empty strings")
    n, k = len(rows), len(cols)
    u = np.asarray(d.get("upper_vals", []), dtype=float)
    l = np.asarray(d.get("lower_vals", []), dtype=float)
    if u.shape != (n, k) or l.shape != (n, k) or not (np.isfinite(u).all() and np.isfinite(l).all()):
        raise ValueError(f"upper_vals {u.shape} and lower_vals {l.shape} must be finite ({n}, {k}) matrices")

    thr = float(d.get("threshold", 50.0))
    is_frac = float(max(u.max(), l.max())) <= 1.0 + 1e-9 and thr <= 1.0
    hi_bound = 1.0 if is_frac else 100.0
    if np.any((u < 0) | (u > hi_bound)) or np.any((l < 0) | (l > hi_bound)):
        raise ValueError(f"upper_vals and lower_vals must lie in [0, {hi_bound:g}]")
    if not (0.0 < thr < hi_bound):
        raise ValueError(f"threshold ({thr}) must lie strictly in (0, {hi_bound:g})")

    if d.get("groups") is not None and len(d["groups"]) != n:
        raise ValueError(f"groups length ({len(d['groups'])}) must match rows ({n})")
    if d.get("ref_rows") is not None:
        refs = [str(r) for r in d["ref_rows"]]
        for r in refs:
            if r not in rows:
                raise ValueError(f"ref_rows entry {r!r} not found in rows")
        if len(set(refs)) >= n:
            raise ValueError("At least one non-reference row is required")
        d["ref_rows"] = refs
    if d.get("colors") is not None and len(d["colors"]) != k:
        raise ValueError(f"colors length ({len(d['colors'])}) must match cols ({k})")
    if d.get("show_delta", "exceptions") not in (False, True, "exceptions"):
        raise ValueError("show_delta must be False, True, or 'exceptions'")

    d["rows"] = rows
    d["cols"] = cols
    d["upper_vals"] = u.tolist()
    d["lower_vals"] = l.tolist()
    d["threshold"] = thr
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T54 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "rows" in raw and len(raw["rows"]) != len(default_data()["rows"]):
            raw.setdefault("groups", None)
            raw.setdefault("ref_rows", [])
        if "cols" in raw and len(raw["cols"]) != len(default_data()["cols"]):
            raw.setdefault("colors", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Paired horizontal bar small-multiples matrix across models and tasks."""
    d = adapt_data(data)

    fig, ax = plt.subplots(figsize=style.figsize(3.65))
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.14, top=0.90)

    res = charts.paired_bar_matrix(
        ax,
        d["rows"],
        d["cols"],
        d["upper_vals"],
        d["lower_vals"],
        groups=d.get("groups"),
        ref_rows=d.get("ref_rows") or None,
        upper_label=d.get("upper_label", "State change"),
        lower_label=d.get("lower_label", "Score change"),
        threshold=float(d.get("threshold", 50.0)),
        xlabel=d.get("xlabel", r"Item-specific share (%)"),
        colors=d.get("colors"),
        show_delta=d.get("show_delta", "exceptions"),
        fontsize=7.6,
    )
    ax.set_title(d.get("title", "Paired item-specific shares across models and tasks"), pad=6)

    stats = {
        "cohort": int(res["cohort"]),
        "n_cells": int(res["n_cells"]),
        "lower_larger": int(res["lower_larger"]),
        "above_threshold": int(res["above_threshold"]),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
