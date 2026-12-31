"""T55 · Atomic paired minimal-edit trajectory divergence.
Single-concept template wrapping figkit.charts.paired_divergence(): paired trajectories sharing
an early common prefix before diverging across a checkpoint window, with signed gap shading,
vertical checkpoint bands, compact start readout, and repelled right-edge endpoint labels."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "x": {"type": "list[float]", "required": True, "desc": "Strictly increasing x coordinates (e.g., layer indices)"},
    "y_a": {"type": "list[float]", "required": True, "desc": "Primary trajectory values (e.g., original prompt)"},
    "y_b": {"type": "list[float]", "required": True, "desc": "Paired edited trajectory values"},
    "label_a": {"type": "str", "required": False, "desc": "Endpoint label for y_a"},
    "label_b": {"type": "str", "required": False, "desc": "Endpoint label for y_b"},
    "checkpoints": {"type": "list[float]", "required": False, "shape": (2,), "desc": "Optional [x_start, x_stop] sampled checkpoint window"},
    "shade_gap": {"type": "bool", "required": False, "desc": "Shade signed divergence gap between curves (default True)"},
    "start_note": {"type": "str", "required": False, "desc": "Optional legend callout caption at the start checkpoint"},
    "digits": {"type": "int", "required": False, "desc": "Decimal precision for endpoint/gap labels (default 2)"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T55."""
    shared = [2.2, 0.5, 1.35, 1.6]
    return {
        "x": [float(v) for v in range(14, 37)],
        "y_a": shared + [
            1.82, 2.4, 0.73, 0.91, 0.64, 1.65, 1.86, 0.93, 1.3, 2.8,
            3.4, 5.2, 6.45, 7.2, 9.15, 8.3, 7.1, 5.95, 5.46,
        ],
        "y_b": shared + [
            1.76, 2.18, 0.25, 0.48, 0.02, -0.85, -2.1, -1.96, -1.7, -0.1,
            0.12, -2.3, -1.39, -0.46, -1.95, -1.71, -2.82, -2.15, -1.88,
        ],
        "label_a": "Original",
        "label_b": "Edited",
        "checkpoints": [18.0, 36.0],
        "shade_gap": True,
        "start_note": "Layer 18",
        "digits": 2,
        "xlabel": "Layer",
        "ylabel": "Candidate margin (logits)",
        "title": "Paired minimal-edit trajectory divergence",
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 3:
        raise ValueError(f"T55 CSV requires x, y_a, and y_b columns, got {names}")
    x_key = next((k for k in ("x", "layer", "step", "t") if k in cols), names[0])
    rem = [k for k in names if k != x_key]
    a_key = next((k for k in ("y_a", "original", "a") if k in cols), rem[0])
    b_key = next((k for k in ("y_b", "edited", "b") if k in cols), next(k for k in rem if k != a_key))
    xs = [float(v) for v in cols[x_key]]
    out = {
        "x": xs,
        "y_a": [float(v) for v in cols[a_key]],
        "y_b": [float(v) for v in cols[b_key]],
        "checkpoints": [xs[0], xs[-1]],
        "start_note": None,
    }
    if a_key != "y_a":
        out["label_a"] = a_key
    if b_key != "y_b":
        out["label_b"] = b_key
    return out


def _normalize(d: dict) -> dict:
    xs = np.asarray(d.get("x", []), dtype=float)
    a = np.asarray(d.get("y_a", []), dtype=float)
    b = np.asarray(d.get("y_b", []), dtype=float)
    if xs.ndim != 1 or xs.size < 2 or not np.isfinite(xs).all() or not np.all(np.diff(xs) > 0):
        raise ValueError("x must be a strictly increasing finite 1D list with >= 2 points")
    if a.shape != xs.shape or b.shape != xs.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError(f"y_a ({a.shape}) and y_b ({b.shape}) must match x ({xs.shape}) with finite values")
    if d.get("checkpoints") is not None:
        cp = np.asarray(d["checkpoints"], dtype=float)
        if cp.shape != (2,) or not (cp[0] < cp[1]) or not np.isin(cp, xs).all():
            raise ValueError("checkpoints must be two increasing sampled values present in x")
        d["checkpoints"] = [float(cp[0]), float(cp[1])]
    digits = int(d.get("digits", 2))
    if digits < 0:
        raise ValueError("digits must be nonnegative")
    d["x"] = [float(v) for v in xs]
    d["y_a"] = [float(v) for v in a]
    d["y_b"] = [float(v) for v in b]
    d["digits"] = digits
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T55 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "x" in raw and "checkpoints" not in raw:
            raw["checkpoints"] = None
            raw.setdefault("start_note", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Paired minimal-edit trajectory divergence with shaded gap and checkpoint bands."""
    d = adapt_data(data)

    fig, ax = plt.subplots(figsize=style.figsize(2.85))
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.18, top=0.88)

    cp = tuple(d["checkpoints"]) if d.get("checkpoints") is not None else None
    res = charts.paired_divergence(
        ax,
        d["x"],
        d["y_a"],
        d["y_b"],
        label_a=d.get("label_a", "Original"),
        label_b=d.get("label_b", "Edited"),
        checkpoints=cp,
        shade_gap=bool(d.get("shade_gap", True)),
        xlabel=d.get("xlabel", "Layer"),
        ylabel=d.get("ylabel", "Candidate margin (logits)"),
        digits=int(d.get("digits", 2)),
        start_note=d.get("start_note"),
        fontsize=7.6,
    )
    ax.set_title(d.get("title", "Paired minimal-edit trajectory divergence"), pad=6)

    stats = {
        "common_prefix": int(res["common_prefix"]),
        "gap_start": style.r_half(float(res["window_gaps"][0]), 3),
        "gap_end": style.r_half(float(res["window_gaps"][1]), 3),
        "gap_area": style.r_half(float(res["gap_area"]), 2),
        "final_gap": style.r_half(float(res["final_gap"]), 3),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
