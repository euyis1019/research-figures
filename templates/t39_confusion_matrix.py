"""T39 · Atomic pure-vector confusion matrix with WCAG-AA auto-ink cells.
Single-concept template wrapping figkit.charts.confusion_matrix(): 100% vector pcolormesh
(0 raster images in PDF/SVG), row-normalized percentages, WCAG-safe auto foreground ink per
cell, and slim non-shrinking inset colorbar."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "matrix": {"type": "matrix", "required": True, "desc": "2D count or percentage matrix (rows=true, cols=predicted)"},
    "x_labels": {"type": "list[str]", "required": True, "desc": "Predicted class column labels"},
    "y_labels": {"type": "list[str]", "required": True, "desc": "True class row labels"},
    "normalize": {"type": "bool", "required": False, "desc": "Row-normalize cells to percentages (default: True)"},
    "cmap": {"type": "str", "required": False, "desc": "Tint colormap hue (e.g. 'blue', 'teal', 'red')"},
    "fmt": {"type": "str", "required": False, "desc": "Cell value format string (default: '{:.0f}')"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "title": {"type": "str", "required": False, "desc": "Panel title"},
    "show_colorbar": {"type": "bool", "required": False, "desc": "Show slim inset colorbar"},
}


def default_data() -> dict:
    return {
        "matrix": [
            [86.0, 7.0, 4.0, 3.0],
            [6.0, 82.0, 8.0, 4.0],
            [3.0, 9.0, 81.0, 7.0],
            [2.0, 5.0, 6.0, 87.0],
        ],
        "x_labels": ["Fact", "Math", "Code", "Safe"],
        "y_labels": ["Fact", "Math", "Code", "Safe"],
        "normalize": True,
        "cmap": "blue",
        "fmt": "{:.0f}",
        "xlabel": "predicted class",
        "ylabel": "true class",
        "title": "Row-normalized confusion matrix (%)",
        "show_colorbar": True,
    }


def _csv_adapter(path):
    m = io.load_csv_matrix(path)
    return {
        "matrix": m["values"],
        "x_labels": m["col_labels"],
        "y_labels": m["row_labels"],
    }


def _normalize(d: dict) -> dict:
    mat = np.asarray(d["matrix"], dtype=float)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError("matrix must be a non-empty 2D array")
    if not np.all(np.isfinite(mat)):
        raise ValueError("matrix entries must be finite numbers")
    if len(d["y_labels"]) != mat.shape[0]:
        raise ValueError(f"y_labels length ({len(d['y_labels'])}) must match matrix rows ({mat.shape[0]})")
    if len(d["x_labels"]) != mat.shape[1]:
        raise ValueError(f"x_labels length ({len(d['x_labels'])}) must match matrix cols ({mat.shape[1]})")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Pure-vector row-normalized confusion matrix with WCAG-AA auto-ink labels."""
    d = adapt_data(data)
    mat = np.asarray(d["matrix"], dtype=float)
    x_labels = list(d["x_labels"])
    y_labels = list(d["y_labels"])

    fig, ax = plt.subplots(figsize=(round(style.venue_width() * 0.62, 2), 2.85))
    fig.subplots_adjust(left=0.16, right=0.84, bottom=0.19, top=0.87)

    charts.confusion_matrix(
        ax, mat, x_labels, y_labels,
        cmap=d["cmap"], normalize=bool(d["normalize"]), fmt=d["fmt"],
        fontsize=7.4, xlabel=d["xlabel"], ylabel=d["ylabel"],
        show_colorbar=bool(d["show_colorbar"]),
    )
    ax.set_box_aspect(1)
    ax.set_title(d["title"])

    vals = mat.copy()
    if d["normalize"]:
        rs = vals.sum(axis=1, keepdims=True)
        vals = np.divide(vals, np.where(rs == 0, 1.0, rs)) * 100.0
    diag = np.diag(vals)
    stats = {
        "diag_mean_pct": style.r_half(float(diag.mean()), 1),
        "diag_min_pct": style.r_half(float(diag.min()), 1),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
