"""T0 · Starter skeleton (`make_figs.py` template).
Copy to `<project>/<chapter>/make_figs.py` with `<project>/figkit` alongside.
Supports `--data`, `--dump-data`, `--schema`, `--theme`, `--font`, `--venue`, `--audit`.
Every draw() function records the numbers it draws into `stats`."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import matplotlib.pyplot as plt
import numpy as np

DATA_SCHEMA = {
    "x": {"type": "list[float]", "required": True, "desc": "Shared x-axis coordinates (>= 2 points)"},
    "early_y": {"type": "list[float]", "required": True, "desc": "Panel (a) y-series matching len(x)"},
    "late_y": {"type": "list[float]", "required": True, "desc": "Panel (b) y-series matching len(x)"},
    "panel_titles": {"type": "list[str]", "required": False, "desc": "Two subplot titles [left, right]"},
    "series_label": {"type": "str", "required": False, "desc": "Legend label for the plotted series"},
    "xlabel": {"type": "str", "required": False, "desc": "Shared x-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Left panel y-axis label"},
}


def default_data() -> dict:
    x = np.linspace(0.0, 1.0, 50)
    return io.json_ready({
        "x": x,
        "early_y": x ** 2,
        "late_y": x ** 2,
        "panel_titles": ["(a) Early", "(b) Late"],
        "series_label": "series",
        "xlabel": "step",
        "ylabel": "loss (toy)",
    })


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    out = {}
    if "x" in cols:
        out["x"] = cols["x"]
    if "early_y" in cols:
        out["early_y"] = cols["early_y"]
    elif "y" in cols:
        out["early_y"] = cols["y"]
    if "late_y" in cols:
        out["late_y"] = cols["late_y"]
    elif "y" in cols:
        out["late_y"] = cols["y"]
    return out


def _normalize(d: dict) -> dict:
    n = len(d["x"])
    if n < 2:
        raise ValueError("t0_skeleton: 'x' must have at least 2 points")
    if len(d["early_y"]) != n or len(d["late_y"]) != n:
        raise ValueError(
            f"t0_skeleton: x ({n}), early_y ({len(d['early_y'])}), and late_y ({len(d['late_y'])}) must match"
        )
    if len(d["panel_titles"]) != 2:
        raise ValueError("t0_skeleton: 'panel_titles' must contain exactly 2 titles")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Starter 1x2 curve skeleton with aligned x-labels and STATS recording."""
    d = adapt_data(data)
    REDS, BLUES = style.REDS, style.BLUES
    stats = {}

    x = np.asarray(d["x"], dtype=float)
    ys = (np.asarray(d["early_y"], dtype=float), np.asarray(d["late_y"], dtype=float))
    fig, axes = plt.subplots(1, 2, figsize=style.figsize(2.4), gridspec_kw=dict(wspace=0.38))
    for ax, fam, y, title in zip(axes, (REDS, BLUES), ys, d["panel_titles"]):
        ax.plot(x, y, color=fam[1], label=d["series_label"])
        ax.set_xlabel(d["xlabel"])
        ax.set_title(title)
    axes[0].set_ylabel(d["ylabel"])
    axes[0].legend(loc="upper left")
    stats["example_max"] = float(max(ys[0].max(), ys[1].max()))
    style.align_xlabels(fig, axes)
    stats["example_row_misalignment_pt"] = style.check_row(fig, axes)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
