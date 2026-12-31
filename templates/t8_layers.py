"""T8 · Status / layer diagram.
One framed axis, no grid, no ticks; each row = a coloured bar with contrasting text, evidence in
INK2 to its right; colour = status (neutral / red / blue / theme dark); footer = reading direction."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

_VALID_STATUS = ("holds", "worse", "better", "open")

DATA_SCHEMA = {
    "rows": {"type": "list[dict]", "required": True, "desc": "Layer entries [{label, status, evidence}]"},
    "status_labels": {"type": "dict", "required": False, "desc": "Legend labels for holds/worse/better/open"},
    "title": {"type": "str", "required": False, "desc": "Figure title"},
    "xlabel": {"type": "str", "required": False, "desc": "Footer reading-direction label"},
}


def default_data() -> dict:
    return {
        "rows": [
            {"label": "weight identity, fixed updates", "status": "holds", "evidence": "Paper-A"},
            {"label": "same trajectory, local quadratic", "status": "holds", "evidence": "Paper-B"},
            {"label": "validation loss", "status": "worse", "evidence": "Paper-C, Paper-D"},
            {"label": "benchmarks", "status": "better", "evidence": "Paper-E, Paper-F, Paper-G"},
            {"label": "after SFT / continued training", "status": "open", "evidence": "Paper-H"},
            {"label": "deployment (quantization)", "status": "open", "evidence": "Paper-I, Paper-J"},
        ],
        "status_labels": {
            "holds": "holds by construction",
            "worse": "decay still ahead",
            "better": "merge on par or better",
            "open": "little evidence yet",
        },
        "title": r"Example evidence for merging $\approx$ decay",
        "xlabel": r"closer to what users care about  $\longrightarrow$  less evidence",
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    if not all(k in cols for k in ("label", "status", "evidence")):
        raise ValueError("t8_layers CSV requires 'label', 'status', and 'evidence' columns")
    rows = [
        {"label": str(l), "status": str(s).strip().lower(), "evidence": str(e)}
        for l, s, e in zip(cols["label"], cols["status"], cols["evidence"])
    ]
    return {"rows": rows}


def _normalize(d: dict) -> dict:
    for idx, row in enumerate(d["rows"]):
        for key in ("label", "status", "evidence"):
            if key not in row:
                raise ValueError(f"t8_layers: row {idx} missing required key '{key}'")
        if row["status"] not in _VALID_STATUS:
            raise ValueError(f"t8_layers: row {idx} has invalid status {row['status']!r}; expected {_VALID_STATUS}")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Status / layer diagram."""
    d = adapt_data(data)
    REDS, BLUES, INK2 = style.REDS, style.BLUES, style.INK2
    stats = {}
    sl = d["status_labels"]
    status = {
        "holds": (INK2, 1, sl.get("holds", "holds by construction")),
        "worse": (REDS[2], 1, sl.get("worse", "decay still ahead")),
        "better": (BLUES[2], 1, sl.get("better", "merge on par or better")),
        "open": (style.THEME["dark"], 0.55, sl.get("open", "little evidence yet")),
    }
    rows = d["rows"]
    fig, ax = plt.subplots(figsize=style.figsize(3.0))
    style.no_grid(ax, facecolor=style.THEME["face"])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
    fig.subplots_adjust(left=0.03, right=0.97)
    BAR_W, H = 0.42, 0.66
    for i, row in enumerate(rows):
        col, alpha, _ = status[row["status"]]
        y = len(rows) - 1 - i
        bar, = ax.barh(y, BAR_W, height=H, left=0, color=col, alpha=alpha)
        tc = style.contrast_text(bar.get_facecolor())
        ax.text(0.008, y, f"{i + 1}  {row['label']}", va="center", ha="left", fontsize=9, color=tc)
        ax.text(BAR_W + 0.012, y, row["evidence"], va="center", ha="left", fontsize=9, color=INK2)
    ax.set_xlim(0, 1); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(handles=[Patch(color=c, alpha=a, label=l) for c, a, l in status.values()],
              loc="upper right", fontsize=8)
    ax.set_title(d["title"])
    ax.set_xlabel(d["xlabel"])
    stats["layer_count"] = len(rows)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
