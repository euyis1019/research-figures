"""T9 · Categorical dot plot on a log axis with two shaded regions.
Region = axvspan in THEME["region_alt"] vs. the default face, split by an INK2 dashed line,
captions in INK2 at the top. Category labels: up to 3 short lines, never rotated."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import numpy as np
import matplotlib.pyplot as plt

DATA_SCHEMA = {
    "labels": {"type": "list[str]", "required": True, "desc": "Category tick labels (up to 3 short lines)"},
    "values": {"type": "list[float]", "required": True, "desc": "Positive values plotted on log y-axis"},
    "value_texts": {"type": "list[str]", "required": False, "desc": "Formatted callout strings above each dot"},
    "roles": {"type": "list[str]", "required": False, "desc": "Per-dot colour role ('strong'|'good'|'bad')"},
    "split": {"type": "float", "required": True, "desc": "Vertical dashed divider x-position between regions"},
    "region_labels": {"type": "list[str]", "required": False, "desc": "Two region captions [left, right]"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "title": {"type": "str", "required": False, "desc": "Figure title"},
}


def _fmt_scale(v: float) -> str:
    if v >= 1e12:
        return f"{v / 1e12:g}T"
    if v >= 1e9:
        return f"{v / 1e9:g}B"
    if v >= 1e6:
        return f"{v / 1e6:g}M"
    return f"{v:g}"


def default_data() -> dict:
    return {
        "labels": [
            "readout\nonly\n(Method-A)",
            "extrapolated\nreadout\n(Method-B)",
            "data order\n\n(Method-C)",
            "no fixed\nhorizon\n(Method-D)",
            "averaging in\nthe optimizer\n(Method-E)",
        ],
        "values": [1e12, 2e9, 1.5e9, 3e8, 8e9],
        "value_texts": ["1T", "2B", "1.5B", "300M", "8B"],
        "roles": ["strong", "good", "bad", "bad", "bad"],
        "split": 1.5,
        "region_labels": ["trajectory unchanged", "trajectory changed"],
        "ylabel": "largest model in\npublic evidence",
        "title": "Readout-only merging is the sole example above 10B",
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    out = {}
    for k in ("labels", "label", "category"):
        if k in cols:
            out["labels"] = [str(v).replace("\\n", "\n") for v in cols[k]]
            break
    for k in ("values", "value"):
        if k in cols:
            out["values"] = cols[k]
            break
    if "value_texts" in cols:
        out["value_texts"] = [str(v) for v in cols["value_texts"]]
    elif "text" in cols:
        out["value_texts"] = [str(v) for v in cols["text"]]
    elif "values" in out:
        out["value_texts"] = [_fmt_scale(float(v)) for v in out["values"]]
    if "roles" in cols:
        out["roles"] = [str(v) for v in cols["roles"]]
    elif "role" in cols:
        out["roles"] = [str(v) for v in cols["role"]]
    elif "values" in out:
        out["roles"] = ["good" if i < 2 else "bad" for i in range(len(out["values"]))]
    return out


def _normalize(d: dict) -> dict:
    n = len(d["labels"])
    if n < 2 or len(d["values"]) != n:
        raise ValueError("t9_category_log: 'labels' and 'values' must match in length (>= 2)")
    vals = np.asarray(d["values"], dtype=float)
    if np.any(vals <= 0):
        raise ValueError("t9_category_log: all 'values' must be strictly positive for log y-axis")
    if len(d["value_texts"]) != n:
        d["value_texts"] = [_fmt_scale(float(v)) for v in vals]
    if len(d["roles"]) != n:
        split = float(d["split"])
        d["roles"] = ["good" if i < split else "bad" for i in range(n)]
    if len(d["region_labels"]) != 2:
        raise ValueError("t9_category_log: 'region_labels' must contain 2 strings")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Categorical dot plot on a log axis with two shaded regions."""
    d = adapt_data(data)
    REDS, BLUES, INK, INK2 = style.REDS, style.BLUES, style.INK, style.INK2
    stats = {}

    role_map = {"strong": BLUES[2], "good": BLUES[1], "bad": REDS[1]}
    labels = d["labels"]
    values = [float(v) for v in d["values"]]
    texts = d["value_texts"]
    colors = [role_map.get(r, BLUES[1]) for r in d["roles"]]
    split = float(d["split"])

    fig, ax = plt.subplots(figsize=style.figsize(3.0))
    x = np.arange(len(labels))
    ax.axvspan(-0.5, split, color=style.THEME["region_alt"], lw=0, zorder=0)
    ax.axvline(split, color=INK2, lw=1.0, ls=style.DASH_S)
    for xx, v, c, t in zip(x, values, colors, texts):
        ax.plot([xx], [v], **style.dot(c, ms=8, zorder=4))
        ax.text(xx, v * 1.6, t, ha="center", va="bottom", fontsize=9, color=INK)
    y_lo = min(1e8, min(values) / 3.0)
    y_hi = max(3e13, max(values) * 30.0)
    ax.text(0.5 * (-0.5 + split), y_hi * 0.8, d["region_labels"][0], ha="center", va="top", fontsize=9, color=INK2)
    ax.text(0.5 * (split + len(labels) - 0.5), y_hi * 0.8, d["region_labels"][1], ha="center", va="top", fontsize=9, color=INK2)
    ax.set_yscale("log"); ax.set_ylim(y_lo, y_hi)
    if y_lo == 1e8 and y_hi == 3e13:
        ax.set_yticks([1e8, 1e9, 1e10, 1e11, 1e12]); ax.set_yticklabels(["100M", "1B", "10B", "100B", "1T"])
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.minorticks_off()
    ax.set_ylabel(d["ylabel"])
    ax.set_title(d["title"])
    stats["max_model_size"] = max(values)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
