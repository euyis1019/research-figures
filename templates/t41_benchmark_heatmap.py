"""T41 · Atomic column-normalized dual-polarity benchmark heatmap table.
Single-concept template wrapping figkit.charts.benchmark_heatmap(): pure-vector pcolormesh
with independent per-column [min, max] normalization, dual polarity (higher-is-better blue vs.
lower-is-better warm ramp), hero-row outline, unshaded signed % Gain summary row, and WCAG ink."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "methods": {"type": "list[str]", "required": True, "desc": "Method row labels"},
    "cols": {"type": "list[str]", "required": True, "desc": "Metric column headers"},
    "values": {"type": "matrix", "required": True, "desc": "2D score matrix (n_methods x n_metrics)"},
    "higher_better": {"type": "list", "required": True, "desc": "Per-column boolean polarity (True=higher is better)"},
    "hero_rows": {"type": "list[int]", "required": False, "non_empty": False, "desc": "Row indices to outline as hero method(s)"},
    "summary_row": {"type": "list[float]", "required": False, "desc": "Optional unshaded signed bottom summary row"},
    "summary_label": {"type": "str", "required": False, "desc": "Row label for the summary row"},
    "fmt": {"type": "str", "required": False, "desc": "Cell number format string"},
    "title": {"type": "str", "required": False, "desc": "Panel title"},
}


def default_data() -> dict:
    return {
        "methods": ["Base-7B", "SFT-7B", "DPO-7B", "SimPO-7B", "Ours-7B"],
        "cols": ["MMLU ↑", "GSM8K ↑", "Code ↑", "ECE ↓", "Latency ↓"],
        "values": [
            [61.2, 48.4, 34.0, 8.4, 18.2],
            [63.8, 53.1, 38.5, 6.2, 16.5],
            [66.4, 57.6, 42.2, 4.9, 15.8],
            [67.1, 58.9, 43.0, 4.4, 15.4],
            [70.8, 63.4, 48.1, 2.6, 13.9],
        ],
        "higher_better": [True, True, True, False, False],
        "hero_rows": [4],
        "summary_row": [5.5, 7.6, 11.9, 40.9, 9.7],
        "summary_label": "% Gain",
        "fmt": "{:.1f}",
        "title": "Multi-metric benchmark table (per-column normalized)",
    }


def _csv_adapter(path):
    m = io.load_csv_matrix(path)
    cols = m["col_labels"]
    higher = [not ("↓" in c or "down" in c.lower() or "lat" in c.lower() or "ece" in c.lower()) for c in cols]
    return {
        "methods": m["row_labels"],
        "cols": cols,
        "values": m["values"],
        "higher_better": higher,
        "hero_rows": [len(m["row_labels"]) - 1],
        "summary_row": None,
    }


def _normalize(d: dict) -> dict:
    vals = np.asarray(d["values"], dtype=float)
    if vals.ndim != 2 or vals.shape[0] == 0 or vals.shape[1] == 0:
        raise ValueError("values must be a non-empty 2D matrix")
    if len(d["methods"]) != vals.shape[0]:
        raise ValueError(f"methods length ({len(d['methods'])}) must match values rows ({vals.shape[0]})")
    if len(d["cols"]) != vals.shape[1]:
        raise ValueError(f"cols length ({len(d['cols'])}) must match values cols ({vals.shape[1]})")
    hb = [bool(x) for x in d["higher_better"]]
    if len(hb) != vals.shape[1]:
        raise ValueError(f"higher_better length ({len(hb)}) must match cols ({vals.shape[1]})")
    d["higher_better"] = hb
    if d.get("summary_row") is not None and len(d["summary_row"]) != vals.shape[1]:
        raise ValueError(f"summary_row length ({len(d['summary_row'])}) must match cols ({vals.shape[1]})")
    if d.get("hero_rows"):
        for r in d["hero_rows"]:
            if r < 0 or r >= vals.shape[0]:
                raise ValueError(f"hero_rows index {r} out of range for {vals.shape[0]} rows")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Column-normalized dual-polarity benchmark heatmap with hero highlight and % Gain row."""
    d = adapt_data(data)
    values = np.asarray(d["values"], dtype=float)
    summary = None if d.get("summary_row") is None else np.asarray(d["summary_row"], dtype=float)
    hero_rows = list(d.get("hero_rows") or [])

    fig, ax = plt.subplots(figsize=style.figsize(2.85))
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.16, top=0.87)

    res = charts.benchmark_heatmap(
        ax,
        values,
        d["methods"],
        d["cols"],
        higher_better=d["higher_better"],
        hero_rows=hero_rows,
        summary_row=summary,
        summary_label=d.get("summary_label", "% Gain"),
        fmt=d.get("fmt", "{:.1f}"),
        fontsize=7.2,
    )
    ax.set_title(d["title"])

    hero_idx = hero_rows[-1] if hero_rows else values.shape[0] - 1
    stats = {
        "n_methods": res["nrows"],
        "n_metrics": res["ncols"],
        "ours_mmlu": style.r_half(float(values[hero_idx, 0]), 1),
        "ours_ece": style.r_half(float(values[hero_idx, -2 if values.shape[1] >= 2 else -1]), 1),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
