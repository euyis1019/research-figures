"""T34 · Atomic efficiency-accuracy Pareto frontier.
Single-concept template wrapping figkit.charts.pareto_frontier(): log-latency vs. accuracy
scatter, automatically identified non-dominated Pareto curve, shaded dominated region,
haloed direct labels, and hollow isolated reference point."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figkit import charts, io


DATA_SCHEMA = {
    "labels": {"type": "list[str]", "required": True, "desc": "Model labels for each scatter point"},
    "x": {"type": "list[float]", "required": True, "desc": "Efficiency axis values (e.g., latency ms; >0 if log_x)"},
    "y": {"type": "list[float]", "required": True, "desc": "Performance axis values (e.g., benchmark score %)"},
    "is_ref": {"type": "list[bool]", "required": False, "desc": "Optional boolean mask marking isolated reference points"},
    "colors": {"type": "list[str]", "required": False, "desc": "Optional custom hex/color list matching labels"},
    "label_offsets": {
        "type": "dict",
        "required": False,
        "desc": "Optional {label: [x_factor_or_dx, dy, ha, va]} custom direct-label placements",
    },
    "maximize_x": {"type": "bool", "required": False, "desc": "Whether higher x is better (default False for latency)"},
    "maximize_y": {"type": "bool", "required": False, "desc": "Whether higher y is better (default True for accuracy)"},
    "log_x": {"type": "bool", "required": False, "desc": "Use logarithmic x-axis (default True)"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
    "xlim": {"type": "list[float]", "required": False, "desc": "Optional [xmin, xmax] override"},
    "ylim": {"type": "list[float]", "required": False, "desc": "Optional [ymin, ymax] override"},
    "xticks": {"type": "list[float]", "required": False, "desc": "Optional explicit x-tick positions"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T34."""
    return {
        "labels": ["Tiny-B", "SFT-7B", "DPO-7B", "Ours-3B", "Ours-7B", "Ours-14B", "Dense-32B†"],
        "x": [6.2, 14.0, 15.2, 8.5, 14.8, 27.5, 48.0],
        "y": [56.4, 59.8, 62.1, 63.4, 66.8, 69.2, 65.8],
        "is_ref": [False, False, False, False, False, False, True],
        "colors": None,
        "label_offsets": {
            "Tiny-B": [1.12, -1.0, "left", "center"],
            "SFT-7B": [1.12, -0.7, "left", "center"],
            "DPO-7B": [1.14, 0.2, "left", "center"],
            "Ours-3B": [0.88, 1.0, "right", "center"],
            "Ours-7B": [0.88, 1.0, "right", "center"],
            "Ours-14B": [0.88, 0.9, "right", "center"],
            "Dense-32B†": [0.88, -1.4, "right", "center"],
        },
        "maximize_x": False,
        "maximize_y": True,
        "log_x": True,
        "xlabel": "inference latency (ms / query)",
        "ylabel": "mean benchmark score (%)",
        "title": "Accuracy-latency Pareto frontier",
        "xlim": None,
        "ylim": None,
        "xticks": None,
    }


def _parse_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    return str(val).strip().lower() in ("1", "true", "yes", "y")


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 3:
        raise ValueError(f"T34 CSV requires label, x, and y columns, got {names}")
    l_key = next((k for k in ("label", "labels", "model", "name") if k in cols), names[0])
    x_key = next((k for k in ("x", "latency", "lat", "cost", "flops", "time") if k in cols), names[1])
    y_key = next((k for k in ("y", "score", "acc", "accuracy", "f1") if k in cols), names[2])
    r_key = next((k for k in ("is_ref", "ref", "reference") if k in cols), None)
    return {
        "labels": [str(v) for v in cols[l_key]],
        "x": [float(v) for v in cols[x_key]],
        "y": [float(v) for v in cols[y_key]],
        "is_ref": [_parse_bool(v) for v in cols[r_key]] if r_key is not None else None,
        "colors": None,
        "label_offsets": {"_replace": True},
        "xlim": None,
        "ylim": None,
        "xticks": None,
    }


def _normalize(d: dict) -> dict:
    labels = [str(v) for v in d.get("labels", [])]
    n = len(labels)
    if n < 2:
        raise ValueError("labels must contain at least 2 models")
    xs = np.asarray(d.get("x", []), dtype=float)
    ys = np.asarray(d.get("y", []), dtype=float)
    if xs.shape != (n,) or ys.shape != (n,):
        raise ValueError(f"x ({xs.shape}) and y ({ys.shape}) must match labels length ({n})")
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise ValueError("x and y must contain finite numeric values")
    if bool(d.get("log_x", True)) and np.any(xs <= 0):
        raise ValueError("x values must be strictly positive when log_x=True")
    if d.get("is_ref") is not None:
        if len(d["is_ref"]) != n:
            raise ValueError(f"is_ref length ({len(d['is_ref'])}) must match labels ({n})")
        d["is_ref"] = [bool(v) for v in d["is_ref"]]
    if d.get("colors") is not None and len(d["colors"]) != n:
        raise ValueError(f"colors length ({len(d['colors'])}) must match labels ({n})")
    d["labels"] = labels
    d["x"] = [float(v) for v in xs]
    d["y"] = [float(v) for v in ys]
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T34 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "labels" in raw and len(raw["labels"]) != len(default_data()["labels"]):
            raw.setdefault("is_ref", None)
            raw.setdefault("colors", None)
            raw.setdefault("label_offsets", {"_replace": True})
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Efficiency-accuracy Pareto frontier with shaded dominated zone and isolated reference."""
    d = adapt_data(data)
    labels = d["labels"]
    lat = d["x"]
    acc = d["y"]
    is_ref = d.get("is_ref") or [False] * len(labels)
    log_x = bool(d.get("log_x", True))

    if d.get("colors") is not None:
        colors = list(d["colors"])
    elif len(labels) == 7 and is_ref == [False, False, False, False, False, False, True]:
        colors = [
            style.REDS[0], style.REDS[1], style.GRAY,
            style.BLUE, style.BLUE, style.BLUE, style.NAVY,
        ]
    else:
        colors = [style.NAVY if r else style.BLUE for r in is_ref]

    offsets = {k: tuple(v) for k, v in (d.get("label_offsets") or {}).items()}

    fig, ax = plt.subplots(figsize=style.figsize(2.75))
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.19, top=0.87)

    res = charts.pareto_frontier(
        ax, lat, acc, labels,
        colors=colors, is_ref=is_ref,
        maximize_x=bool(d.get("maximize_x", False)),
        maximize_y=bool(d.get("maximize_y", True)),
        log_x=log_x, shade_dominated=True,
        label_offsets=offsets or None, fontsize=6.9,
    )

    xmin_v, xmax_v = float(min(lat)), float(max(lat))
    ymin_v, ymax_v = float(min(acc)), float(max(acc))
    is_canon_x = log_x and xmin_v >= 5.0 and xmax_v <= 55.0 and d.get("xlim") is None
    if d.get("xlim") is not None:
        ax.set_xlim(float(d["xlim"][0]), float(d["xlim"][1]))
    elif is_canon_x:
        ax.set_xlim(4.4, 68.0)
    elif log_x:
        ratio = max(xmax_v / max(xmin_v, 1e-9), 2.0)
        ax.set_xlim(xmin_v / (ratio ** 0.18), xmax_v * (ratio ** 0.22))
    else:
        span_x = max(xmax_v - xmin_v, 1.0)
        ax.set_xlim(xmin_v - 0.18 * span_x, xmax_v + 0.22 * span_x)

    if d.get("xticks") is not None:
        ax.set_xticks(d["xticks"])
        ax.set_xticklabels([f"{v:g}" for v in d["xticks"]])
    elif is_canon_x:
        ax.set_xticks([5, 10, 20, 40, 60])
        ax.set_xticklabels(["5", "10", "20", "40", "60"])

    if d.get("ylim") is not None:
        ax.set_ylim(float(d["ylim"][0]), float(d["ylim"][1]))
    elif ymin_v >= 55.0 and ymax_v <= 70.5:
        ax.set_ylim(53.5, 72.2)
    else:
        span_y = max(ymax_v - ymin_v, 2.0)
        ax.set_ylim(ymin_v - 0.22 * span_y, ymax_v + 0.24 * span_y)

    ax.set_xlabel(d.get("xlabel", "inference latency (ms / query)"))
    ax.set_ylabel(d.get("ylabel", "mean benchmark score (%)"))
    ax.set_title(d.get("title", "Accuracy-latency Pareto frontier"))

    legend_handles = [Line2D([], [], color=style.BLUE, lw=1.7, label="Pareto frontier")]
    ref_indices = [i for i, r in enumerate(is_ref) if r]
    if ref_indices:
        ref_lab = labels[ref_indices[0]] if len(ref_indices) == 1 else "Ref. baseline"
        legend_handles.append(
            Line2D([], [], **style.hollow_dot(style.NAVY, marker="D", ms=4.8, mew=1.0), label=f"{ref_lab} ref.")
        )
    ax.legend(handles=legend_handles, loc="lower right", fontsize=7.0)

    stats = {"n_pareto_models": len(res["pareto_indices"])}
    if "Ours-7B" in labels:
        idx_o7 = labels.index("Ours-7B")
        stats["ours7b_score"] = style.r_half(float(acc[idx_o7]), 2)
        stats["ours7b_latency_ms"] = style.r_half(float(lat[idx_o7]), 2)
    else:
        best_i = int(np.argmax(acc) if d.get("maximize_y", True) else np.argmin(acc))
        stats["best_label"] = labels[best_i]
        stats["best_y"] = style.r_half(float(acc[best_i]), 2)
        stats["best_x"] = style.r_half(float(lat[best_i]), 2)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
