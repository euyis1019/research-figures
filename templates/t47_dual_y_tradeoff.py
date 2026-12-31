"""T47 · Atomic WCAG-safe color-locked dual-Y trade-off curves.
Single-concept template wrapping figkit.charts.dual_y_curves(): paired primary/secondary y-axis
trade-off (e.g., grounded accuracy vs. compute cost) with an equivalence reference band,
top composite readouts, and cleanly placed merged legend."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "x_labels": {"type": "list[str]", "required": True, "desc": "Ordered x-tick labels (e.g. hyperparameter sweep)"},
    "left_vals": {"type": "list[float]", "required": True, "desc": "Primary left y-axis metric values"},
    "right_vals": {"type": "list[float]", "required": True, "desc": "Secondary right y-axis metric values"},
    "left_label": {"type": "str", "required": True, "desc": "Left y-axis label & legend entry"},
    "right_label": {"type": "str", "required": True, "desc": "Right y-axis label & legend entry"},
    "ref_band": {"type": "list[float]", "required": False, "desc": "Optional [lo, hi] equivalence band on left axis"},
    "top_readouts": {"type": "list[str]", "required": False, "desc": "Optional per-x composite summary labels at top"},
    "left_ylim": {"type": "list[float]", "required": False, "desc": "Optional [lo, hi] limits for left y-axis"},
    "right_ylim": {"type": "list[float]", "required": False, "desc": "Optional [lo, hi] limits for right y-axis"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Panel title"},
}


def default_data() -> dict:
    acc = [80.4, 84.2, 86.1, 86.8, 85.4]
    lat = [11.2, 12.1, 13.4, 15.8, 19.6]
    return {
        "x_labels": ["0.0", "0.25", "0.5", "1.0", "2.0"],
        "left_vals": acc,
        "right_vals": lat,
        "left_label": "Accuracy (%)",
        "right_label": "Latency (ms)",
        "ref_band": [84.0, 86.8],
        "top_readouts": [f"u={style.fmt_num(a - 0.35 * l, 1)}" for a, l in zip(acc, lat)],
        "left_ylim": [78.5, 89.2],
        "right_ylim": [9.5, 22.0],
        "xlabel": r"alignment weight $\lambda$",
        "title": "Accuracy-latency trade-off across alignment weight",
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    keys = list(cols)
    if len(keys) < 3:
        raise ValueError(f"Dual-Y CSV needs at least 3 columns (x, left_metric, right_metric); got {keys}")
    xk, lk, rk = keys[0], keys[1], keys[2]
    return {
        "x_labels": [str(v) for v in cols[xk]],
        "left_vals": [float(v) for v in cols[lk]],
        "right_vals": [float(v) for v in cols[rk]],
        "left_label": lk,
        "right_label": rk,
        "ref_band": None,
        "top_readouts": None,
        "left_ylim": None,
        "right_ylim": None,
    }


def _normalize(d: dict) -> dict:
    n = len(d["x_labels"])
    if n < 2 or len(d["left_vals"]) != n or len(d["right_vals"]) != n:
        raise ValueError("x_labels, left_vals, and right_vals must have equal length >= 2")
    if d.get("top_readouts") is not None and len(d["top_readouts"]) != n:
        raise ValueError(f"top_readouts length ({len(d['top_readouts'])}) must match x_labels ({n})")
    for k in ("ref_band", "left_ylim", "right_ylim"):
        v = d.get(k)
        if v is not None and (len(v) != 2 or float(v[0]) >= float(v[1])):
            raise ValueError(f"{k} must be [lo, hi] with lo < hi")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Color-locked WCAG dual-Y trade-off curve with reference band and composite readouts."""
    d = adapt_data(data)
    lam_labels = list(d["x_labels"])
    x = np.arange(len(lam_labels), dtype=float)
    acc = np.asarray(d["left_vals"], dtype=float)
    lat = np.asarray(d["right_vals"], dtype=float)
    ref_band = None if d.get("ref_band") is None else (float(d["ref_band"][0]), float(d["ref_band"][1]))

    fig, ax = plt.subplots(figsize=style.figsize(2.85))
    fig.subplots_adjust(left=0.11, right=0.88, bottom=0.19, top=0.87)

    res = charts.dual_y_curves(
        ax,
        x,
        acc,
        lat,
        left_label=d["left_label"],
        right_label=d["right_label"],
        ref_band=ref_band,
        merge_legend=True,
        legend_loc="lower right",
        top_readouts=d.get("top_readouts"),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(lam_labels)
    ax.set_xlim(-0.35, len(x) - 0.65)
    if d.get("left_ylim") is not None:
        ax.set_ylim(float(d["left_ylim"][0]), float(d["left_ylim"][1]))
    if d.get("right_ylim") is not None:
        res["ax_right"].set_ylim(float(d["right_ylim"][0]), float(d["right_ylim"][1]))
    ax.set_xlabel(d["xlabel"])
    ax.set_title(d["title"])

    stats = {
        "best_acc": float(acc.max()),
        "lat_at_best_acc": float(lat[int(np.argmax(acc))]),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
