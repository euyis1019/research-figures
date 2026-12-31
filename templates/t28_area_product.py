"""T28 · Atomic unit-area P = M x q probability decomposition.
Single-concept template wrapping figkit.charts.area_product_panel(): visual area decomposition
showing how target mass P factors into active-candidate mass M times conditional preference q
before vs. after alignment."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "M": {"type": "list[float]", "required": True, "desc": "Active-candidate mass M in (0, 1] (1 or 2 panels)"},
    "q": {"type": "list[float]", "required": True, "desc": "Conditional target preference q in (0, 1] (1 or 2 panels)"},
    "titles": {"type": "list[str]", "required": False, "desc": "Panel captions (matching length of M)"},
    "target_label": {"type": "str", "required": False, "desc": "Label for target mass rectangle"},
    "rival_label": {"type": "str", "required": False, "desc": "Label for rival mass rectangle"},
    "other_label": {"type": "str", "required": False, "desc": "Label for remaining probability mass"},
    "show_arrow": {"type": "bool", "required": False, "desc": "Draw transition arrow between 2 panels"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T28."""
    return {
        "M": [0.58, 0.82],
        "q": [0.45, 0.78],
        "titles": ["Before alignment", "After alignment"],
        "target_label": "Target",
        "rival_label": "Rival",
        "other_label": "Other",
        "show_arrow": True,
        "title": r"Unit-area factorization $P = M \times q$",
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    m_key = next((k for k in ("M", "m", "mass") if k in cols), None)
    q_key = next((k for k in ("q", "Q", "cond", "pref") if k in cols), None)
    if m_key is None or q_key is None:
        if len(names) >= 2:
            t_key = names[0] if len(names) >= 3 else None
            m_key = names[1] if len(names) >= 3 else names[0]
            q_key = names[2] if len(names) >= 3 else names[1]
        else:
            raise ValueError(f"T28 CSV requires M and q columns, got {names}")
    else:
        t_key = next((k for k in ("title", "titles", "panel", "stage", "label") if k in cols), None)
    out = {
        "M": [float(v) for v in cols[m_key]],
        "q": [float(v) for v in cols[q_key]],
    }
    if t_key is not None:
        out["titles"] = [str(v) for v in cols[t_key]]
    else:
        out["titles"] = None
    return out


def _normalize(d: dict) -> dict:
    m_arr = np.asarray(d.get("M", []), dtype=float)
    q_arr = np.asarray(d.get("q", []), dtype=float)
    if m_arr.ndim != 1 or q_arr.shape != m_arr.shape or m_arr.size not in (1, 2):
        raise ValueError(f"M ({m_arr.shape}) and q ({q_arr.shape}) must be 1D lists of length 1 or 2")
    if not (np.all(np.isfinite(m_arr)) and np.all(np.isfinite(q_arr))):
        raise ValueError("M and q must be finite")
    if np.any((m_arr <= 0) | (m_arr > 1)) or np.any((q_arr <= 0) | (q_arr > 1)):
        raise ValueError("M and q values must lie strictly in (0, 1]")
    if d.get("titles") is not None and len(d["titles"]) != m_arr.size:
        raise ValueError(f"titles length ({len(d['titles'])}) must match M length ({m_arr.size})")
    d["M"] = [float(v) for v in m_arr]
    d["q"] = [float(v) for v in q_arr]
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T28 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "M" in raw and len(raw["M"]) != len(default_data()["M"]):
            raw.setdefault("titles", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Unit-area P = M x q probability decomposition (before vs. after)."""
    d = adapt_data(data)

    fig, ax = plt.subplots(figsize=(round(style.venue_width() * 0.76, 2), 2.75))
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.08, top=0.86)

    res = charts.area_product_panel(
        ax,
        d["M"],
        d["q"],
        titles=d.get("titles"),
        target_label=d.get("target_label", "Target"),
        rival_label=d.get("rival_label", "Rival"),
        other_label=d.get("other_label", "Other"),
        show_arrow=bool(d.get("show_arrow", True)),
        fontsize=7.2,
    )
    ax.set_title(d.get("title", r"Unit-area factorization $P = M \times q$"), pad=4)

    stats = {"prob_before": style.r_half(res["probs"][0], 3)}
    if len(res["probs"]) >= 2:
        stats["prob_after"] = style.r_half(res["probs"][1], 3)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
