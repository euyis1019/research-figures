"""T4 · Slope chart with repelled labels. Single panel, size set by
content. Left = RED (before), right = BLUE (after), optional middle = white diamond.
Labels collide -> repel() + thin leader lines; never shrink the font to fix overlaps."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import math
import matplotlib.pyplot as plt

DATA_SCHEMA = {
    "models": {"type": "list[str]", "required": True, "desc": "Row labels shown on the left"},
    "before": {"type": "list[float]", "required": True, "desc": "Left-stage barrier values"},
    "middle": {"type": "list", "required": False, "non_empty": False, "desc": "Optional middle-stage values (float or null)"},
    "after": {"type": "list[float]", "required": True, "desc": "Right-stage barrier values"},
    "stage_labels": {"type": "list[str]", "required": False, "desc": "Three x-axis stage tick labels"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "title": {"type": "str", "required": False, "desc": "Figure title"},
    "repel_gap": {"type": "float", "required": False, "desc": "Minimum vertical gap between repelled labels"},
}


def default_data() -> dict:
    return {
        "models": ["model-A", "model-B", "model-C", "model-D", "model-E", "model-F"],
        "before": [9.9, 5.9, 6.3, 5.0, 4.6, 7.5],
        "middle": [8.2, None, 6.0, 5.7, 4.8, None],
        "after": [0.9, 0.1, 0.2, 0.4, 0.2, 0.6],
        "stage_labels": ["raw\ninterpolation", "weight\nmatching", "learned\nsymmetries"],
        "ylabel": r"loss barrier $\mathcal{B}$",
        "title": "Loss barriers between independently trained models",
        "repel_gap": 0.62,
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    out = {}
    for k in ("models", "model", "name"):
        if k in cols:
            out["models"] = [str(v) for v in cols[k]]
            break
    if "before" in cols:
        out["before"] = cols["before"]
    if "after" in cols:
        out["after"] = cols["after"]
    if "middle" in cols:
        mid = []
        for v in cols["middle"]:
            if v == "" or v is None or (isinstance(v, str) and v.lower() in ("none", "null", "na", "nan")):
                mid.append(None)
            else:
                mid.append(float(v))
        out["middle"] = mid
    elif "models" in out:
        out["middle"] = [None] * len(out["models"])
    return out


def _normalize(d: dict) -> dict:
    n = len(d["models"])
    if n < 1:
        raise ValueError("t4_slope: 'models' must be non-empty")
    if len(d["before"]) != n or len(d["after"]) != n:
        raise ValueError("t4_slope: 'models', 'before', and 'after' must have the same length")
    mid = d.get("middle")
    if mid is None or len(mid) == 0:
        d["middle"] = [None] * n
    elif len(mid) != n:
        raise ValueError("t4_slope: 'middle' length must match 'models' length")
    else:
        cleaned = []
        for v in mid:
            if v is None or (isinstance(v, float) and math.isnan(v)):
                cleaned.append(None)
            else:
                cleaned.append(float(v))
        d["middle"] = cleaned
    if len(d["stage_labels"]) != 3:
        raise ValueError("t4_slope: 'stage_labels' must contain 3 labels")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Compare raw, matched and learned loss barriers using a slope chart."""
    d = adapt_data(data)
    RED, BLUE, INK, INK2 = style.RED, style.BLUE, style.INK, style.INK2
    stats = {}

    rows = list(zip(d["models"], d["before"], d["middle"], d["after"]))
    fig, ax = plt.subplots(figsize=style.figsize(3.4) if style.VENUE else (4.8, 3.4))
    X0, X1, X2 = 0.0, 0.5, 1.0
    for name, b, m, a in rows:
        ax.plot([X0, X2], [b, a], color=INK2, lw=1.0, alpha=0.55, zorder=2)
        if m is not None:
            ax.plot([X0, X1], [b, m], color=INK2, lw=0.7, ls=(0, (1.5, 2)), alpha=0.7, zorder=2)
            ax.scatter([X1], [m], s=28, marker="D", facecolor="white", edgecolor=INK, linewidth=0.8, zorder=4)
    ax.scatter([X0] * len(rows), [r[1] for r in rows], s=36, color=RED, edgecolor="white", linewidth=0.8, zorder=5)
    ax.scatter([X2] * len(rows), [r[3] for r in rows], s=36, color=BLUE, edgecolor="white", linewidth=0.8, zorder=5)
    ax.axhline(0, color=INK, lw=0.9, ls=style.DASH, zorder=1)

    all_y = [v for r in rows for v in (r[1], r[3]) if v is not None] + [r[2] for r in rows if r[2] is not None]
    y_hi = max(10.6, max(all_y) + 0.7)
    y_lo = min(-0.35, min(all_y) - 0.5)
    gap = float(d["repel_gap"])
    ly = style.repel([r[1] for r in rows], gap, bounds=(max(0.25, y_lo + 0.4), y_hi - 0.4))
    ry = style.repel([r[3] for r in rows], gap, bounds=(max(0.25, y_lo + 0.4), y_hi - 0.4))
    for (name, b, m, a), yl, yr in zip(rows, ly, ry):
        ax.plot([X0 - 0.04, X0 - 0.09], [b, yl], color=INK2, lw=0.5, alpha=0.6)
        ax.text(X0 - 0.11, yl, f"{name}  {style.fmt_num(b, 2)}", ha="right", va="center", fontsize=7.5, color=INK)
        ax.plot([X2 + 0.04, X2 + 0.09], [a, yr], color=INK2, lw=0.5, alpha=0.6)
        ax.text(X2 + 0.11, yr, style.fmt_num(a, 2), ha="left", va="center", fontsize=7.5, color=INK)

    ax.set_xlim(-0.68, 1.32); ax.set_ylim(y_lo, y_hi)
    ax.set_xticks([X0, X1, X2]); ax.set_xticklabels(d["stage_labels"])
    ax.tick_params(axis="x", length=0); ax.grid(axis="x", visible=False)
    ax.set_ylabel(d["ylabel"])
    ax.set_title(d["title"])
    fig.tight_layout()
    stats["mean_before"] = sum(r[1] for r in rows) / len(rows)
    stats["mean_after"] = sum(r[3] for r in rows) / len(rows)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
