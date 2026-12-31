"""T45 · Atomic ridgeline stacked KDE densities across ordered groups.
Single-concept template wrapping figkit.charts.ridgeline(): overlapping pure-NumPy Gaussian KDE
densities across ordered layers/epochs with clean occlusion and dashed group medians."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "layer_names": {"type": "list[str]", "required": True, "desc": "Ordered row/group labels (bottom to top)"},
    "groups": {"type": "list[list[float]]", "required": True, "desc": "Sample arrays for each group (>=2 values each)"},
    "overlap": {"type": "float", "required": False, "desc": "Vertical ridge overlap fraction (default: 0.52)"},
    "fill_alpha": {"type": "float", "required": False, "desc": "Ridge fill alpha"},
    "x_range": {"type": "list[float]", "required": False, "desc": "Optional [xmin, xmax] evaluation domain"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Panel title"},
}


def default_data() -> dict:
    rng = np.random.default_rng(36)
    layer_names = ["Layer 4", "Layer 8", "Layer 12", "Layer 16", "Layer 20", "Layer 24"]
    mus = [0.18, 0.27, 0.41, 0.56, 0.71, 0.80]
    sds = [0.13, 0.14, 0.15, 0.12, 0.10, 0.08]
    groups = [io.json_ready(np.clip(rng.normal(m, s, 80), -0.08, 1.05)) for m, s in zip(mus, sds)]
    return {
        "layer_names": layer_names,
        "groups": groups,
        "overlap": 0.52,
        "fill_alpha": 0.58,
        "x_range": [-0.10, 1.08],
        "xlabel": "grounded alignment score (dashed = median)",
        "title": "Layer-wise alignment density progression",
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    keys = list(cols)
    if len(keys) < 2:
        raise ValueError(f"Ridgeline CSV needs at least 2 columns (group, value); got {keys}")
    lower = {k.lower(): k for k in keys}
    gk = next((lower[c] for c in ("group", "layer", "category", "cohort", "name") if c in lower), keys[0])
    vk = next((lower[c] for c in ("value", "score", "x", "val") if c in lower), keys[1])
    grouped = io.load_csv_groups(path, gk, vk)
    return {
        "layer_names": list(grouped.keys()),
        "groups": list(grouped.values()),
        "x_range": None,
    }


def _normalize(d: dict) -> dict:
    if len(d["layer_names"]) != len(d["groups"]):
        raise ValueError(f"layer_names ({len(d['layer_names'])}) must match groups ({len(d['groups'])})")
    for idx, g in enumerate(d["groups"]):
        if len(g) < 2:
            raise ValueError(f"groups[{idx}] must contain at least 2 samples for KDE")
    if d.get("x_range") is not None:
        xr = d["x_range"]
        if len(xr) != 2 or float(xr[0]) >= float(xr[1]):
            raise ValueError("x_range must be [xmin, xmax] with xmin < xmax")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Stacked overlapping KDE ridgeline densities across ordered transformer layers."""
    d = adapt_data(data)
    groups = [np.asarray(g, dtype=float) for g in d["groups"]]
    xr = None if d.get("x_range") is None else (float(d["x_range"][0]), float(d["x_range"][1]))

    fig, ax = plt.subplots(figsize=style.figsize(2.90))
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.18, top=0.87)

    res = charts.ridgeline(
        ax,
        groups,
        d["layer_names"],
        overlap=float(d["overlap"]),
        show_medians=True,
        fill_alpha=float(d["fill_alpha"]),
        x_range=xr,
    )
    ax.set_xlabel(d["xlabel"])
    ax.set_title(d["title"])

    stats = {
        "layer4_median": res["medians"][0],
        "layer24_median": res["medians"][-1],
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
