"""T5 · Redrawing numbers from a paper's table.
(a) categorical bars: light-to-dark within a family = order/size, BLUE = the "it works" bar;
(b) score vs. #ckpts with value labels and a RED dashed baseline labelled at its right end."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import numpy as np
import matplotlib.pyplot as plt

DATA_SCHEMA = {
    "bar_labels": {"type": "list[str]", "required": True, "desc": "Panel (a) category labels"},
    "bar_values": {"type": "list[float]", "required": True, "desc": "Panel (a) bar heights"},
    "highlight_idx": {"type": "int", "required": False, "desc": "Panel (a) highlighted bar index (default last)"},
    "ckpts": {"type": "list[float]", "required": True, "desc": "Panel (b) positive checkpoint counts (log2 x-axis)"},
    "scores": {"type": "list[float]", "required": True, "desc": "Panel (b) benchmark scores matching ckpts"},
    "baseline": {"type": "float", "required": True, "desc": "Panel (b) horizontal baseline value"},
    "panel_titles": {"type": "list[str]", "required": False, "desc": "Two subplot titles [(a), (b)]"},
    "xlabels": {"type": "list[str]", "required": False, "desc": "Two x-axis labels [(a), (b)]"},
    "ylabels": {"type": "list[str]", "required": False, "desc": "Two y-axis labels [(a), (b)]"},
}


def default_data() -> dict:
    return {
        "bar_labels": ["SGD", "SGD\n+M", "EMA\nreset", "offline\nmean"],
        "bar_values": [1.00, 1.03, 0.97, 0.04],
        "highlight_idx": 3,
        "ckpts": [1, 2, 4, 8, 16],
        "scores": [60.3, 62.8, 63.4, 63.8, 63.6],
        "baseline": 62.7,
        "panel_titles": ["(a) Absorbed in the loop", "(b) Checkpoint averaging"],
        "xlabels": ["averaging scheme", "checkpoints in the window"],
        "ylabels": ["stationary excess (rel.)", "benchmark average"],
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    out = {}
    if "bar_labels" in cols and "bar_values" in cols:
        out["bar_labels"] = [str(v) for v in cols["bar_labels"]]
        out["bar_values"] = cols["bar_values"]
        out["highlight_idx"] = len(out["bar_values"]) - 1
    elif "label" in cols and "value" in cols:
        out["bar_labels"] = [str(v) for v in cols["label"]]
        out["bar_values"] = cols["value"]
        out["highlight_idx"] = len(out["bar_values"]) - 1
    if "ckpts" in cols and "scores" in cols:
        out["ckpts"] = cols["ckpts"]
        out["scores"] = cols["scores"]
    elif "N" in cols and "score" in cols:
        out["ckpts"] = cols["N"]
        out["scores"] = cols["score"]
    return out


def _normalize(d: dict) -> dict:
    if len(d["bar_labels"]) != len(d["bar_values"]) or len(d["bar_labels"]) < 1:
        raise ValueError("t5_paper_numbers: 'bar_labels' and 'bar_values' must match in length (>= 1)")
    if len(d["ckpts"]) != len(d["scores"]) or len(d["ckpts"]) < 2:
        raise ValueError("t5_paper_numbers: 'ckpts' and 'scores' must match in length (>= 2)")
    if np.any(np.asarray(d["ckpts"], dtype=float) <= 0):
        raise ValueError("t5_paper_numbers: 'ckpts' must be strictly positive for log2 x-axis")
    if len(d["panel_titles"]) != 2 or len(d["xlabels"]) != 2 or len(d["ylabels"]) != 2:
        raise ValueError("t5_paper_numbers: 'panel_titles', 'xlabels', 'ylabels' must each have length 2")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Redrawing numbers from a paper's table."""
    d = adapt_data(data)
    REDS, BLUES = style.REDS, style.BLUES
    stats = {}

    fig, axes = plt.subplots(1, 2, figsize=style.figsize(2.5) if style.VENUE else (5.6, 2.5), gridspec_kw=dict(width_ratios=[0.9, 1.1], wspace=0.4))

    ax = axes[0]
    vals = np.asarray(d["bar_values"], dtype=float)
    labels = list(d["bar_labels"])
    hi_idx = int(d.get("highlight_idx", len(vals) - 1)) % len(vals)
    non_hi = [i for i in range(len(vals)) if i != hi_idx]
    bar_colors = []
    for i in range(len(vals)):
        if i == hi_idx:
            bar_colors.append(BLUES[1])
        else:
            rank = non_hi.index(i)
            bar_colors.append(REDS[min(rank, len(REDS) - 1)])
    xs = np.arange(len(vals))
    ax.bar(xs, vals, color=bar_colors, width=0.62)
    y_top = max(1.25, float(vals.max()) * 1.22)
    style.label_values(ax, xs, vals, dy=0.025 * y_top)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylim(0, y_top); ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(d["ylabels"][0])
    ax.set_xlabel(d["xlabels"][0])
    ax.set_title(d["panel_titles"][0])

    ax = axes[1]
    N = np.asarray(d["ckpts"], dtype=float)
    score = np.asarray(d["scores"], dtype=float)
    base = float(d["baseline"])
    ax.plot(N, score, "-o", color=BLUES[1], mec="white", mew=0.8, ms=6, lw=1.4)
    span = max(float(max(score.max(), base) - min(score.min(), base)), 1.0)
    if len(score) == 5 and np.allclose(score, [60.3, 62.8, 63.4, 63.8, 63.6]):
        dys = [-0.35, 0.28, 0.28, 0.28, 0.28]
    else:
        dys = [-0.10 * span] + [0.08 * span] * (len(score) - 1)
    style.label_values(ax, N, score, fmt="{:.1f}", dy=dys)
    ax.axhline(base, color=REDS[1], lw=1.0, ls=style.DASH_S, zorder=1.8)
    ax.text(float(N[-1]), base - 0.07 * span, f"baseline {style.fmt_num(base, 1)}",
            ha="right", va="top", fontsize=7, color=REDS[2])
    ax.set_xscale("log", base=2)
    ax.set_xticks(N); ax.set_xticklabels([f"{int(n)}" if float(n).is_integer() else f"{n:g}" for n in N])
    ax.minorticks_off()
    ax.set_xlim(float(N.min()) * 0.8, float(N.max()) * 1.25)
    ax.set_ylim(min(59.2, float(min(score.min(), base)) - 0.30 * span),
                max(64.8, float(max(score.max(), base)) + 0.28 * span))
    ax.set_xlabel(d["xlabels"][1]); ax.set_ylabel(d["ylabels"][1])
    ax.set_title(d["panel_titles"][1])
    stats["best_N"] = int(N[int(np.argmax(score))])
    stats["best_minus_base"] = float(score.max() - base)

    style.align_xlabels(fig, axes)
    stats["row_misalignment_pt"] = style.check_row(fig, axes)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
