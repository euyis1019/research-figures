"""T25 · Atomic cubic-Bezier alluvial share-redistribution diagram.
Single-concept template wrapping figkit.charts.alluvial_ribbon(): pure-vector cubic Bezier
ribbons comparing two 100% share breakdowns (e.g., parameter/energy share vs. gain share)
with repelled side percentages and WCAG-AA interior ribbon labels."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "labels": {"type": "list[str]", "required": True, "desc": "Category names for each ribbon"},
    "left_shares": {"type": "list[float]", "required": True, "desc": "Non-negative left-side shares (normalized to 100%)"},
    "right_shares": {"type": "list[float]", "required": True, "desc": "Non-negative right-side shares (normalized to 100%)"},
    "right_sublabels": {"type": "list[str]", "required": False, "desc": "Optional per-category secondary label on right side"},
    "left_title": {"type": "str", "required": False, "desc": "Left column header"},
    "right_title": {"type": "str", "required": False, "desc": "Right column header"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
    "colors": {"type": "list[str]", "required": False, "desc": "Optional custom hex/color list matching labels"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T25."""
    return {
        "labels": ["Core Attn", "Mid MLP", "Gate Proj", "Residual"],
        "left_shares": [14.2, 34.8, 18.5, 32.5],
        "right_shares": [46.4, 21.6, 24.8, 7.2],
        "right_sublabels": ["3.3x yield", "0.6x", "1.3x", "0.2x"],
        "left_title": "Parameter share",
        "right_title": "Gain share",
        "title": "Energy vs. functional gain redistribution",
        "colors": None,
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 3:
        raise ValueError(f"T25 CSV requires label, left_share, and right_share columns, got {names}")
    l_key = next((k for k in ("label", "labels", "category", "name") if k in cols), names[0])
    ls_key = next((k for k in ("left_share", "left_shares", "left", "source") if k in cols), names[1])
    rs_key = next((k for k in ("right_share", "right_shares", "right", "target") if k in cols), names[2])
    sub_key = next((k for k in ("right_sublabel", "right_sublabels", "sublabel", "yield") if k in cols), None)
    out = {
        "labels": [str(v) for v in cols[l_key]],
        "left_shares": [float(v) for v in cols[ls_key]],
        "right_shares": [float(v) for v in cols[rs_key]],
        "right_sublabels": [str(v) for v in cols[sub_key]] if sub_key is not None else None,
        "colors": None,
    }
    return out


def _normalize(d: dict) -> dict:
    labels = [str(v) for v in d.get("labels", [])]
    ls = np.asarray(d.get("left_shares", []), dtype=float)
    rs = np.asarray(d.get("right_shares", []), dtype=float)
    n = len(labels)
    if n < 2:
        raise ValueError("labels must contain at least 2 categories")
    if ls.shape != (n,) or rs.shape != (n,):
        raise ValueError(f"left_shares ({ls.shape}) and right_shares ({rs.shape}) must match labels ({n})")
    if not (np.all(np.isfinite(ls)) and np.all(np.isfinite(rs))):
        raise ValueError("left_shares and right_shares must be finite")
    if np.any(ls < 0) or np.any(rs < 0) or ls.sum() <= 0 or rs.sum() <= 0:
        raise ValueError("left_shares and right_shares must be non-negative with positive sums")
    if d.get("right_sublabels") is not None and len(d["right_sublabels"]) != n:
        raise ValueError(f"right_sublabels length ({len(d['right_sublabels'])}) must match labels ({n})")
    if d.get("colors") is not None and len(d["colors"]) != n:
        raise ValueError(f"colors length ({len(d['colors'])}) must match labels ({n})")
    d["labels"] = labels
    d["left_shares"] = [float(v) for v in ls]
    d["right_shares"] = [float(v) for v in rs]
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T25 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "labels" in raw and len(raw["labels"]) != len(default_data()["labels"]):
            raw.setdefault("right_sublabels", None)
            raw.setdefault("colors", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Cubic-Bezier alluvial ribbon comparing energy share vs. functional gain share."""
    d = adapt_data(data)

    fig, ax = plt.subplots(figsize=style.figsize(2.85))
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.06, top=0.88)

    res = charts.alluvial_ribbon(
        ax,
        d["left_shares"],
        d["right_shares"],
        d["labels"],
        colors=d.get("colors"),
        left_title=d.get("left_title", "Parameter share"),
        right_title=d.get("right_title", "Gain share"),
        right_sublabels=d.get("right_sublabels"),
        fontsize=7.2,
    )
    ax.set_title(d.get("title", "Energy vs. functional gain redistribution"), pad=4)

    stats = {
        "core_attn_left_pct": style.r_half(float(res["left_pct"][0]), 1),
        "core_attn_right_pct": style.r_half(float(res["right_pct"][0]), 1),
        "core_attn_ratio": style.r_half(float(res["ratios"][0]), 2),
        "top_label": d["labels"][0],
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
