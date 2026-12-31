"""T24 · Atomic low-rank / budget recovery curves.
Single-concept template wrapping figkit.charts.recovery_curves(): multi-series recovery curves
with IQR uncertainty bands, shaded plateau zone, bold highlighted knee tick, and hollow/dashed
isolated reference series."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figkit import charts, io


DATA_SCHEMA = {
    "x_labels": {"type": "list[str]", "required": True, "desc": "Tick labels along the rank/budget axis"},
    "x": {"type": "list[float]", "required": False, "desc": "Numeric x positions (defaults to 0..N-1)"},
    "series": {
        "type": "list[dict]",
        "required": True,
        "desc": "Series dicts with label, mean, and optional lo, hi, ref, color, marker",
    },
    "highlight_idx": {"type": "int", "required": False, "desc": "Optional x-tick index to highlight in bold teal"},
    "plateau_span": {"type": "list[float]", "required": False, "desc": "Optional [x0, x1] shaded saturation zone"},
    "plateau_label": {"type": "str", "required": False, "desc": "Optional annotation inside the plateau zone"},
    "ref_legend_label": {"type": "str", "required": False, "desc": "Legend entry for hollow dashed reference series"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
    "xlim": {"type": "list[float]", "required": False, "desc": "Optional [xmin, xmax] override"},
    "ylim": {"type": "list[float]", "required": False, "desc": "Optional [ymin, ymax] override"},
    "yticks": {"type": "list[float]", "required": False, "desc": "Optional explicit y-tick positions"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T24."""
    return {
        "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        "x_labels": ["1", "2", "4", "8", "16", "32"],
        "series": [
            {
                "label": "Subspace A (ours)",
                "mean": [0.18, 0.44, 0.72, 0.89, 0.94, 0.96],
                "lo": [0.13, 0.38, 0.66, 0.85, 0.91, 0.93],
                "hi": [0.24, 0.50, 0.78, 0.93, 0.97, 0.98],
                "ref": [0.15, 0.39, 0.66, 0.84, 0.90, 0.93],
                "marker": "o",
            },
            {
                "label": "Subspace B",
                "mean": [0.10, 0.25, 0.48, 0.69, 0.80, 0.85],
                "lo": [0.06, 0.20, 0.42, 0.63, 0.75, 0.80],
                "hi": [0.14, 0.31, 0.54, 0.75, 0.85, 0.90],
                "ref": [0.08, 0.21, 0.43, 0.62, 0.74, 0.79],
                "marker": "^",
            },
            {
                "label": "Random basis",
                "mean": [0.02, 0.05, 0.11, 0.21, 0.35, 0.51],
                "lo": [0.00, 0.02, 0.07, 0.16, 0.29, 0.45],
                "hi": [0.04, 0.08, 0.15, 0.26, 0.41, 0.57],
                "marker": "s",
            },
        ],
        "highlight_idx": 3,
        "plateau_span": [2.75, 5.25],
        "plateau_label": "saturation plateau",
        "ref_legend_label": "Ref-V4†",
        "xlabel": r"subspace rank $k$",
        "ylabel": "recovered alignment fraction",
        "title": "Low-rank recovery vs. subspace budget",
        "xlim": None,
        "ylim": None,
        "yticks": None,
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 2:
        raise ValueError(f"T24 CSV requires an x column and at least one series column, got {names}")
    x_key = next((k for k in ("x_label", "x_labels", "k", "rank", "budget", "x") if k in cols), names[0])
    raw_x = cols[x_key]
    x_labels = [str(int(v)) if isinstance(v, float) and v.is_integer() else str(v) for v in raw_x]
    n = len(x_labels)

    grouped: dict[str, dict] = {}
    order: list[str] = []
    for col in names:
        if col == x_key:
            continue
        base, field = col, "mean"
        for suf in ("_lo", "_hi", "_ref"):
            if col.endswith(suf) and len(col) > len(suf):
                base, field = col[:-len(suf)], suf[1:]
                break
        if base not in grouped:
            grouped[base] = {"label": base}
            order.append(base)
        grouped[base][field] = [float(v) for v in cols[col]]

    series = [grouped[k] for k in order if "mean" in grouped[k]]
    if not series:
        raise ValueError(f"T24 CSV found no main series columns in {names}")
    return {
        "x": [float(i) for i in range(n)],
        "x_labels": x_labels,
        "series": series,
        "highlight_idx": None,
        "plateau_span": None,
        "plateau_label": "",
        "xlim": None,
        "ylim": None,
        "yticks": None,
    }


def _normalize(d: dict) -> dict:
    x_labels = [str(v) for v in d.get("x_labels", [])]
    if len(x_labels) < 2:
        raise ValueError("x_labels must contain at least 2 points")
    d["x_labels"] = x_labels
    n = len(x_labels)

    if d.get("x") is None:
        d["x"] = [float(i) for i in range(n)]
    else:
        xs = np.asarray(d["x"], dtype=float)
        if xs.ndim != 1 or len(xs) != n or not np.all(np.isfinite(xs)):
            raise ValueError(f"x must be a finite 1D sequence matching x_labels length ({n})")
        d["x"] = [float(v) for v in xs]

    series = d.get("series")
    if not isinstance(series, list) or len(series) == 0:
        raise ValueError("series must be a non-empty list of series dicts")

    clean_series = []
    for idx, spec in enumerate(series):
        if not isinstance(spec, dict) or "mean" not in spec:
            raise ValueError(f"series[{idx}] must be a dict containing 'mean'")
        mean = np.asarray(spec["mean"], dtype=float)
        if mean.ndim != 1 or len(mean) != n or not np.all(np.isfinite(mean)):
            raise ValueError(f"series[{idx}]['mean'] must have length {n} with finite values")
        item = {
            "label": str(spec.get("label", f"Series {idx + 1}")),
            "mean": [float(v) for v in mean],
        }
        for key in ("lo", "hi", "ref"):
            val = spec.get(key)
            if val is not None:
                arr = np.asarray(val, dtype=float)
                if arr.ndim != 1 or len(arr) != n or not np.all(np.isfinite(arr)):
                    raise ValueError(f"series[{idx}][{key!r}] must have length {n} with finite values")
                item[key] = [float(v) for v in arr]
        if ("lo" in item) != ("hi" in item):
            raise ValueError(f"series[{idx}] must supply both 'lo' and 'hi' together")
        if spec.get("color") is not None:
            item["color"] = str(spec["color"])
        if spec.get("marker") is not None:
            item["marker"] = str(spec["marker"])
        clean_series.append(item)
    d["series"] = clean_series

    if d.get("highlight_idx") is not None:
        hi = int(d["highlight_idx"])
        if not (0 <= hi < n):
            raise ValueError(f"highlight_idx {hi} out of bounds for {n} points")
        d["highlight_idx"] = hi
    if d.get("plateau_span") is not None:
        ps = [float(v) for v in d["plateau_span"]]
        if len(ps) != 2 or not all(np.isfinite(ps)):
            raise ValueError("plateau_span must be a 2-element finite list [x0, x1]")
        d["plateau_span"] = ps
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T24 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        n_def = len(default_data()["x_labels"])
        if "x_labels" in raw and len(raw["x_labels"]) != n_def:
            raw.setdefault("x", None)
            raw.setdefault("highlight_idx", None)
            raw.setdefault("plateau_span", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Low-rank subspace recovery curves with IQR bands, plateau, and isolated reference."""
    d = adapt_data(data)
    ks = np.asarray(d["x"], dtype=float)
    x_labels = d["x_labels"]

    palette = [style.BLUE, style.ORANGE, style.SLATE, style.TEAL, style.PURPLE]
    markers = ["o", "^", "s", "D", "v"]
    series = []
    y_vals = []
    has_ref = False
    for idx, spec in enumerate(d["series"]):
        entry = {
            "label": spec["label"],
            "mean": spec["mean"],
            "color": spec.get("color") or palette[idx % len(palette)],
            "marker": spec.get("marker") or markers[idx % len(markers)],
        }
        y_vals.extend(spec["mean"])
        if "lo" in spec and "hi" in spec:
            entry["lo"] = spec["lo"]
            entry["hi"] = spec["hi"]
            y_vals.extend(spec["lo"])
            y_vals.extend(spec["hi"])
        if "ref" in spec:
            entry["ref"] = spec["ref"]
            y_vals.extend(spec["ref"])
            has_ref = True
        series.append(entry)

    fig, ax = plt.subplots(figsize=style.figsize(2.75))
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.19, top=0.87)

    plateau_span = tuple(d["plateau_span"]) if d.get("plateau_span") is not None else None
    charts.recovery_curves(
        ax,
        ks,
        series,
        x_labels=x_labels,
        highlight_idx=d.get("highlight_idx"),
        plateau_span=plateau_span,
        show_zero=True,
        xlabel=d.get("xlabel", r"subspace rank $k$"),
        ylabel=d.get("ylabel", "recovered alignment fraction"),
    )

    step = float(np.median(np.diff(ks))) if len(ks) > 1 else 1.0
    if d.get("xlim") is not None:
        ax.set_xlim(d["xlim"][0], d["xlim"][1])
    else:
        ax.set_xlim(float(ks[0]) - 0.35 * step, float(ks[-1]) + 0.35 * step)

    ymin_v, ymax_v = float(min(y_vals)), float(max(y_vals))
    if d.get("ylim") is not None:
        y0, y1 = float(d["ylim"][0]), float(d["ylim"][1])
        ax.set_ylim(y0, y1)
    elif ymin_v >= -0.02 and ymax_v <= 1.02:
        y0, y1 = -0.06, 1.08
        ax.set_ylim(y0, y1)
    else:
        span = max(ymax_v - ymin_v, 0.2)
        y0, y1 = ymin_v - 0.12 * span, ymax_v + 0.24 * span
        ax.set_ylim(y0, y1)

    if d.get("yticks") is not None:
        ax.set_yticks(d["yticks"])
    elif y0 == -0.06 and y1 == 1.08:
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])

    if plateau_span is not None and d.get("plateau_label"):
        ax.text(
            0.5 * (plateau_span[0] + plateau_span[1]),
            y0 + 0.14 * (y1 - y0),
            d["plateau_label"],
            ha="center", va="bottom",
            fontsize=7.0, color=style.TEAL_DEEP, bbox=style.bb(),
        )
    ax.set_title(d.get("title", "Low-rank recovery vs. subspace budget"))

    handles, labels = ax.get_legend_handles_labels()
    ref_lab = d.get("ref_legend_label")
    if has_ref and ref_lab:
        handles.append(Line2D(
            [], [], color=style.INK2, lw=1.05, ls=(0, (2.2, 1.8)), marker="o",
            mfc="white", mec=style.INK2, ms=3.9, mew=0.9, label=ref_lab,
        ))
        labels.append(ref_lab)
    ax.legend(handles=handles, labels=labels, loc="upper left", fontsize=7.0, ncol=2, columnspacing=0.9)

    hi_idx = d["highlight_idx"] if d.get("highlight_idx") is not None else len(ks) - 1
    stats = {}
    if len(series) >= 3 and hi_idx == 3 and x_labels[hi_idx] == "8":
        stats["k8_ours_mean"] = style.r_half(float(series[0]["mean"][hi_idx]), 3)
        stats["k8_subspace_b_mean"] = style.r_half(float(series[1]["mean"][hi_idx]), 3)
        stats["k8_random_mean"] = style.r_half(float(series[2]["mean"][hi_idx]), 3)
    else:
        for spec in series:
            stats[f"val_{spec['label']}"] = style.r_half(float(spec["mean"][hi_idx]), 3)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
