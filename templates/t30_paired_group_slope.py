"""T30 · Atomic paired group-slope chart.
Single-concept template wrapping figkit.charts.group_slope(): faded individual subject/model
paired trajectories layered behind bold group means and distinct endpoint markers."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "x_labels": {"type": "list[str]", "required": True, "shape": (2,), "desc": "Two endpoint labels, e.g. ['Pre', 'Post']"},
    "group_names": {"type": "list[str]", "required": True, "desc": "Legend label for each group"},
    "groups": {
        "type": "list",
        "required": True,
        "desc": "List of groups; each group is a 2D list of [pre, post] pairs of shape (n_subjects, 2)",
    },
    "colors": {"type": "list[str]", "required": False, "desc": "Optional custom hex/color list matching group_names"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
    "delta_unit": {"type": "str", "required": False, "desc": "Unit suffix for mean delta badges (default 'pp')"},
    "ylim": {"type": "list[float]", "required": False, "desc": "Optional [ymin, ymax] override"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T30."""
    rng = np.random.default_rng(21)
    n = 10
    base_pre = rng.normal(58.0, 4.5, n)
    g_control = np.column_stack([base_pre, base_pre + rng.normal(1.8, 1.9, n)])
    base_pre2 = rng.normal(59.0, 4.2, n)
    g_ours = np.column_stack([base_pre2, base_pre2 + rng.normal(9.6, 2.1, n)])
    return {
        "x_labels": ["Pre", "Post"],
        "group_names": ["Control", "Aligned (ours)"],
        "groups": [io.json_ready(g_control), io.json_ready(g_ours)],
        "colors": None,
        "ylabel": "grounded accuracy (%)",
        "xlabel": "evaluation checkpoint",
        "title": "Paired model shifts: control vs. aligned",
        "delta_unit": "pp",
        "ylim": None,
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 3:
        raise ValueError(f"T30 CSV requires group, pre, and post columns, got {names}")
    g_key = next((k for k in ("group", "condition", "method", "name") if k in cols), names[0])
    rem = [k for k in names if k != g_key]
    pre_key = next((k for k in ("pre", "before", "x0") if k in cols), rem[0])
    post_key = next((k for k in ("post", "after", "x1") if k in cols), next(k for k in rem if k != pre_key))
    buckets: dict[str, list[list[float]]] = {}
    for g, v0, v1 in zip(cols[g_key], cols[pre_key], cols[post_key]):
        buckets.setdefault(str(g), []).append([float(v0), float(v1)])
    return {
        "x_labels": [pre_key.capitalize(), post_key.capitalize()],
        "group_names": list(buckets.keys()),
        "groups": list(buckets.values()),
        "colors": None,
        "ylim": None,
    }


def _normalize(d: dict) -> dict:
    x_labels = [str(v) for v in d.get("x_labels", [])]
    if len(x_labels) != 2:
        raise ValueError(f"x_labels must have length 2, got {len(x_labels)}")
    g_names = [str(v) for v in d.get("group_names", [])]
    groups = d.get("groups", [])
    if len(g_names) < 1 or len(groups) != len(g_names):
        raise ValueError(f"groups ({len(groups)}) must be non-empty and match group_names ({len(g_names)})")
    clean_groups = []
    for idx, grp in enumerate(groups):
        arr = np.asarray(grp, dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)):
            raise ValueError(f"groups[{idx}] must be a non-empty finite (n, 2) matrix, got shape {arr.shape}")
        clean_groups.append(arr.tolist())
    if d.get("colors") is not None and len(d["colors"]) != len(g_names):
        raise ValueError(f"colors length ({len(d['colors'])}) must match group_names ({len(g_names)})")
    d["x_labels"] = x_labels
    d["group_names"] = g_names
    d["groups"] = clean_groups
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T30 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "group_names" in raw and len(raw["group_names"]) != len(default_data()["group_names"]):
            raw.setdefault("colors", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Faded individual paired trajectories behind bold group means."""
    d = adapt_data(data)
    groups = [np.asarray(g, dtype=float) for g in d["groups"]]
    n_groups = len(groups)

    default_cols = [style.SLATE, style.BLUE, style.ORANGE, style.TEAL, style.PURPLE]
    default_inks = [style.SLATE_DARK, style.BLUE_DEEP, style.ORANGE_DEEP, style.TEAL_DEEP, style.PURPLE_DEEP]
    colors = d["colors"] if d.get("colors") is not None else [default_cols[i % len(default_cols)] for i in range(n_groups)]

    fig, ax = plt.subplots(figsize=style.figsize(2.75))
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.19, top=0.87)

    res = charts.group_slope(
        ax,
        d["x_labels"],
        groups,
        colors=colors,
        group_names=d["group_names"],
        line_alpha=0.38,
        group_gap=1.1,
    )

    all_vals = np.concatenate([g.ravel() for g in groups])
    vmin, vmax = float(all_vals.min()), float(all_vals.max())
    if d.get("ylim") is not None:
        y0, y1 = float(d["ylim"][0]), float(d["ylim"][1])
        ax.set_ylim(y0, y1)
    elif vmin >= 47.0 and vmax <= 76.0:
        y0, y1 = 44.0, 82.0
        ax.set_ylim(y0, y1)
    else:
        span = max(vmax - vmin, 2.0)
        y0, y1 = vmin - 0.16 * span, vmax + 0.34 * span
        ax.set_ylim(y0, y1)

    badge_y = 78.2 if (y0 == 44.0 and y1 == 82.0) else (y1 - 0.10 * (y1 - y0))
    unit = d.get("delta_unit", "pp")
    unit_str = f" {unit}" if unit else ""

    for gi, (pair, delta) in enumerate(zip(res["xs"], res["deltas"])):
        xm = 0.5 * (pair[0] + pair[1])
        col = default_inks[gi % len(default_inks)] if d.get("colors") is None else colors[gi]
        if style.wcag_contrast_ratio(col, style.infobox().get("fc", style.THEME["face"])) < 4.5:
            col = style.INK
        ax.text(
            xm, badge_y, f"mean {style.fmt_num(float(delta), 1, sign=True)}{unit_str}",
            ha="center", va="center", fontsize=7.0, fontweight="bold",
            color=col, bbox=style.infobox(),
        )

    ax.set_ylabel(d.get("ylabel", "grounded accuracy (%)"))
    ax.set_xlabel(d.get("xlabel", "evaluation checkpoint"))
    ax.set_title(d.get("title", "Paired model shifts: control vs. aligned"))
    ax.legend(loc="lower right", fontsize=7.0)

    stats = {}
    if n_groups == 2 and d["group_names"][0] == "Control":
        stats["control_delta"] = style.r_half(float(res["deltas"][0]), 2)
        stats["ours_delta"] = style.r_half(float(res["deltas"][1]), 2)
    else:
        for name, delta in zip(d["group_names"], res["deltas"]):
            stats[f"delta_{name}"] = style.r_half(float(delta), 2)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
