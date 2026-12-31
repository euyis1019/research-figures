"""T26 · Atomic X-crossing state-feedback curves.
Single-concept template wrapping figkit.charts.crossing_curves(): two opposing regime curves
with 95% CI ribbons, exact piecewise intersection ring, direct endpoint readouts, and
zero-line reference."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "x": {"type": "list[float]", "required": False, "desc": "Numeric x positions (defaults to 0..N-1)"},
    "x_labels": {"type": "list[str]", "required": False, "desc": "Optional x-tick labels"},
    "y1": {"type": "list[float]", "required": True, "desc": "First curve mean values"},
    "y2": {"type": "list[float]", "required": True, "desc": "Second (opposing) curve mean values"},
    "y1_ci": {"type": "list[float]", "required": False, "desc": "Optional symmetric 95% CI half-widths for y1"},
    "y2_ci": {"type": "list[float]", "required": False, "desc": "Optional symmetric 95% CI half-widths for y2"},
    "label1": {"type": "str", "required": False, "desc": "Legend label for y1"},
    "label2": {"type": "str", "required": False, "desc": "Legend label for y2"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
    "mark_crossing": {"type": "bool", "required": False, "desc": "Draw ring and callout at exact intersection"},
    "show_endpoints": {"type": "bool", "required": False, "desc": "Annotate direct endpoint values"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T26."""
    return {
        "x": [0.0, 1.0, 2.0, 3.0, 4.0],
        "x_labels": ["0.0", "0.25", "0.50", "0.75", "1.0"],
        "y1": [-0.42, -0.14, 0.16, 0.44, 0.68],
        "y2": [0.56, 0.31, 0.08, -0.19, -0.45],
        "y1_ci": [0.06, 0.05, 0.05, 0.06, 0.07],
        "y2_ci": [0.07, 0.06, 0.05, 0.06, 0.06],
        "label1": "Grounded signal",
        "label2": "Prior shortcut",
        "xlabel": r"intervention strength $\gamma$",
        "ylabel": "signed feedback score",
        "title": "Opposing regime crossover under intervention",
        "mark_crossing": True,
        "show_endpoints": True,
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 3:
        raise ValueError(f"T26 CSV requires x, y1, and y2 columns, got {names}")
    x_key = next((k for k in ("x", "gamma", "step", "x_label") if k in cols), names[0])
    rem = [k for k in names if k != x_key and not k.endswith("_ci") and k != "x_label"]
    if len(rem) < 2:
        raise ValueError(f"T26 CSV requires two curve columns besides {x_key!r}, got {names}")
    y1_key = "y1" if "y1" in cols else rem[0]
    y2_key = "y2" if "y2" in cols else next(k for k in rem if k != y1_key)
    ci1_key = next((k for k in (f"{y1_key}_ci", "y1_ci") if k in cols), None)
    ci2_key = next((k for k in (f"{y2_key}_ci", "y2_ci") if k in cols), None)
    raw_x = cols[x_key]
    n = len(raw_x)
    x_labels = [str(v) for v in cols["x_label"]] if "x_label" in cols else [
        f"{v:g}" if isinstance(v, float) else str(v) for v in raw_x
    ]
    out = {
        "x": [float(i) for i in range(n)],
        "x_labels": x_labels,
        "y1": [float(v) for v in cols[y1_key]],
        "y2": [float(v) for v in cols[y2_key]],
        "y1_ci": [float(v) for v in cols[ci1_key]] if ci1_key is not None else None,
        "y2_ci": [float(v) for v in cols[ci2_key]] if ci2_key is not None else None,
    }
    if y1_key != "y1":
        out["label1"] = y1_key
    if y2_key != "y2":
        out["label2"] = y2_key
    return out


def _normalize(d: dict) -> dict:
    y1 = np.asarray(d.get("y1", []), dtype=float)
    y2 = np.asarray(d.get("y2", []), dtype=float)
    if y1.ndim != 1 or len(y1) < 2 or y2.shape != y1.shape:
        raise ValueError(f"y1 ({y1.shape}) and y2 ({y2.shape}) must be matching 1D arrays with >= 2 points")
    if not (np.all(np.isfinite(y1)) and np.all(np.isfinite(y2))):
        raise ValueError("y1 and y2 must contain finite numbers")
    n = len(y1)
    if d.get("x") is None:
        d["x"] = [float(i) for i in range(n)]
    else:
        xs = np.asarray(d["x"], dtype=float)
        if xs.shape != (n,) or not np.all(np.isfinite(xs)):
            raise ValueError(f"x must have length {n} with finite values")
        d["x"] = [float(v) for v in xs]
    if d.get("x_labels") is not None:
        if len(d["x_labels"]) != n:
            raise ValueError(f"x_labels length ({len(d['x_labels'])}) must match y1 ({n})")
        d["x_labels"] = [str(v) for v in d["x_labels"]]
    for ck in ("y1_ci", "y2_ci"):
        if d.get(ck) is not None:
            ci = np.asarray(d[ck], dtype=float)
            if ci.shape != (n,) or not np.all(np.isfinite(ci)) or np.any(ci < 0):
                raise ValueError(f"{ck} must have length {n} with finite non-negative values")
            d[ck] = [float(v) for v in ci]
    d["y1"] = [float(v) for v in y1]
    d["y2"] = [float(v) for v in y2]
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T26 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        n_def = len(default_data()["y1"])
        if "y1" in raw and len(raw["y1"]) != n_def:
            raw.setdefault("x", None)
            raw.setdefault("x_labels", None)
            raw.setdefault("y1_ci", None)
            raw.setdefault("y2_ci", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """X-crossing state-feedback curves with 95% CI ribbons and exact crossing ring."""
    d = adapt_data(data)
    x = np.asarray(d["x"], dtype=float)
    y_align = np.asarray(d["y1"], dtype=float)
    y_prior = np.asarray(d["y2"], dtype=float)
    ci_align = None if d.get("y1_ci") is None else np.asarray(d["y1_ci"], dtype=float)
    ci_prior = None if d.get("y2_ci") is None else np.asarray(d["y2_ci"], dtype=float)

    fig, ax = plt.subplots(figsize=style.figsize(2.75))
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.19, top=0.87)

    ax.axhline(0.0, color=style.MID, lw=0.8, ls=style.DASH_S, zorder=1)
    res = charts.crossing_curves(
        ax,
        x,
        y_align,
        y_prior,
        y1_ci=ci_align,
        y2_ci=ci_prior,
        x_labels=d.get("x_labels"),
        label1=d.get("label1", "Grounded signal"),
        label2=d.get("label2", "Prior shortcut"),
        mark_crossing=bool(d.get("mark_crossing", True)),
        show_endpoints=bool(d.get("show_endpoints", True)),
        fontsize=6.9,
    )

    hi_vals = np.concatenate([
        y_align + (ci_align if ci_align is not None else 0.0),
        y_prior + (ci_prior if ci_prior is not None else 0.0),
    ])
    lo_vals = np.concatenate([
        y_align - (ci_align if ci_align is not None else 0.0),
        y_prior - (ci_prior if ci_prior is not None else 0.0),
    ])
    ylo_d, yhi_d = float(lo_vals.min()), float(hi_vals.max())
    if ylo_d >= -0.60 and yhi_d <= 0.80:
        y0, y1_lim = -0.78, 0.96
    else:
        span_y = max(yhi_d - ylo_d, 0.4)
        y0, y1_lim = ylo_d - 0.30 * span_y, yhi_d + 0.30 * span_y

    step_x = float(np.median(np.diff(x))) if len(x) > 1 else 1.0
    x_span = float(x[-1] - x[0]) or 1.0
    ax.set_xlim(float(x[0]) - 0.35 * step_x, float(x[-1]) + 0.35 * step_x)
    ax.set_ylim(y0, y1_lim)

    crossing = res["crossing"]
    if crossing is not None and bool(d.get("mark_crossing", True)):
        cx, cy = crossing
        cx_norm = (cx - float(x[0])) / x_span
        dx = 0.1375 * x_span
        dy = 0.195 * (y1_lim - y0)
        tx = cx + dx if cx + dx < float(x[-1]) - 0.15 * x_span else cx - dx
        ha = "left" if tx >= cx else "right"
        ty = min(cy + dy, y1_lim - 0.14 * (y1_lim - y0))
        ax.annotate(
            f"crossing ({style.fmt_num(cx_norm, 2)})",
            xy=(cx, cy),
            xytext=(tx, ty),
            ha=ha, va="bottom", fontsize=7.0, color=style.INK,
            bbox=style.bb(),
            arrowprops=dict(arrowstyle="-|>", color=style.INK2, lw=0.8, shrinkA=1, shrinkB=4),
            zorder=6,
        )
        stats = {
            "crossing_x_norm": style.r_half(cx_norm, 3),
            "crossing_y": style.r_half(cy, 3),
        }
    else:
        stats = {"crossing_x_norm": None, "crossing_y": None}

    ax.set_xlabel(d.get("xlabel", r"intervention strength $\gamma$"))
    ax.set_ylabel(d.get("ylabel", "signed feedback score"))
    ax.set_title(d.get("title", "Opposing regime crossover under intervention"))
    ax.legend(loc="lower center", ncol=2, fontsize=7.0)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
