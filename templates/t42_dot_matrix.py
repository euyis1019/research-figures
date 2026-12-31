"""T42 · Atomic 2D bubble / dot matrix encoding frequency (area) and effect (color).
Single-concept template wrapping figkit.charts.dot_matrix(): dual-channel matrix scatter with
signed diverging colorbar (pure vector, 0 raster) and clean top size legend."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "rows": {"type": "list[str]", "required": True, "desc": "Row entity labels"},
    "cols": {"type": "list[str]", "required": True, "desc": "Column task/condition labels"},
    "sizes": {"type": "matrix", "required": True, "desc": "Non-negative 2D matrix encoded by bubble area"},
    "effects": {"type": "matrix", "required": True, "desc": "Signed 2D matrix encoded by diverging fill color"},
    "size_range": {"type": "list[float]", "required": False, "desc": "Min/max marker area [s_min, s_max]"},
    "size_label": {"type": "str", "required": False, "desc": "Top size-legend title"},
    "color_label": {"type": "str", "required": False, "desc": "Colorbar label"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Panel title"},
}


def default_data() -> dict:
    return {
        "rows": ["Head-3", "Head-7", "MLP-12", "Gate-16", "MLP-20"],
        "cols": ["Math", "Code", "QA", "Logic", "OOD"],
        "sizes": [
            [72.0, 48.0, 35.0, 64.0, 28.0],
            [40.0, 82.0, 54.0, 46.0, 62.0],
            [88.0, 76.0, 68.0, 84.0, 52.0],
            [62.0, 70.0, 85.0, 78.0, 90.0],
            [30.0, 44.0, 60.0, 50.0, 74.0],
        ],
        "effects": [
            [1.6, 0.4, -0.8, 1.2, -1.1],
            [-0.5, 1.8, 0.6, -0.4, 0.9],
            [2.1, 1.5, 1.1, 1.9, 0.7],
            [1.3, 1.6, 2.2, 1.7, 2.4],
            [-1.4, -0.7, 0.3, -0.9, 1.1],
        ],
        "size_range": [20.0, 140.0],
        "size_label": "Active share (%)",
        "color_label": r"Effect $\Delta z$",
        "xlabel": "evaluation task",
        "title": "Component activity and effect size across tasks",
    }


def _csv_adapter(path):
    m = io.load_csv_matrix(path)
    eff = np.asarray(m["values"], dtype=float)
    abs_eff = np.abs(np.nan_to_num(eff, nan=0.0))
    span = float(abs_eff.max()) or 1.0
    sizes = (20.0 + 80.0 * (abs_eff / span)).tolist()
    return {
        "rows": m["row_labels"],
        "cols": m["col_labels"],
        "sizes": sizes,
        "effects": m["values"],
    }


def _normalize(d: dict) -> dict:
    sz = np.asarray(d["sizes"], dtype=float)
    ef = np.asarray(d["effects"], dtype=float)
    if sz.shape != ef.shape or sz.ndim != 2:
        raise ValueError(f"sizes shape {sz.shape} must match effects shape {ef.shape} as 2D matrices")
    if len(d["rows"]) != sz.shape[0]:
        raise ValueError(f"rows length ({len(d['rows'])}) must match matrix rows ({sz.shape[0]})")
    if len(d["cols"]) != sz.shape[1]:
        raise ValueError(f"cols length ({len(d['cols'])}) must match matrix cols ({sz.shape[1]})")
    if np.any(sz < 0):
        raise ValueError("sizes must be non-negative")
    if d.get("size_range") is not None and len(d["size_range"]) != 2:
        raise ValueError("size_range must be [s_min, s_max]")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """2D bubble/dot matrix encoding activation frequency (size) and signed effect (color)."""
    d = adapt_data(data)
    sizes = np.asarray(d["sizes"], dtype=float)
    effects = np.asarray(d["effects"], dtype=float)
    s_rng = tuple(float(v) for v in d.get("size_range", [20.0, 140.0]))

    fig, ax = plt.subplots(figsize=style.figsize(3.15))
    fig.subplots_adjust(left=0.16, right=0.84, bottom=0.16, top=0.74)

    res = charts.dot_matrix(
        ax,
        sizes,
        effects,
        d["rows"],
        d["cols"],
        size_range=s_rng,
        size_label=d["size_label"],
        color_label=d["color_label"],
        show_colorbar=True,
        show_size_legend=True,
    )
    ax.set_xlabel(d["xlabel"])
    ax.set_title(d["title"], pad=34)

    stats = {
        "size_min": res["size_min"],
        "size_max": res["size_max"],
        "max_effect": style.r_half(float(np.nanmax(effects)), 2),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
