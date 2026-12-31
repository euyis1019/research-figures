"""T12 · Grouped bars (methods x benchmarks) next to a horizontal leaderboard, 1x2 row.
Colour = role, not identity: baselines in GRAY / REDS light-to-dark, "ours" = BLUE, so the
contribution is the only saturated blue in the figure. Value labels via label_values(), no
ticks on the categorical axis, grid only along the value axis. Records drawn numbers in STATS."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import numpy as np
import matplotlib.pyplot as plt

DATA_SCHEMA = {
    "benchmarks": {"type": "list[str]", "required": True, "desc": "Panel (a) benchmark names along x-axis"},
    "methods": {"type": "list[dict]", "required": True, "desc": "Panel (a) methods [{name, values}] matching benchmarks"},
    "highlight_method": {"type": "str", "required": False, "desc": "Method name highlighted in BLUE (default 'ours')"},
    "leaderboard": {"type": "list[dict]", "required": True, "desc": "Panel (b) leaderboard entries [{name, score}]"},
    "panel_titles": {"type": "list[str]", "required": False, "desc": "Two subplot titles [(a), (b)]"},
    "xlabels": {"type": "list[str]", "required": False, "desc": "Two x-axis labels [(a), (b)]"},
    "ylabel_left": {"type": "str", "required": False, "desc": "Panel (a) y-axis label"},
}


def default_data() -> dict:
    ours_vals = [64.1, 55.9, 35.0]
    ours_avg = style.r_half(float(np.mean(ours_vals)), 1)
    return {
        "benchmarks": ["MMLU", "GSM8K", "HumanEval"],
        "methods": [
            {"name": "baseline A", "values": [61.2, 48.0, 30.5]},
            {"name": "baseline B", "values": [63.0, 52.4, 33.1]},
            {"name": "ours", "values": ours_vals},
        ],
        "highlight_method": "ours",
        "leaderboard": [
            {"name": "model 1", "score": 41.3},
            {"name": "model 2", "score": 44.9},
            {"name": "model 3", "score": 46.0},
            {"name": "ours", "score": ours_avg},
            {"name": "model 4", "score": 47.8},
        ],
        "panel_titles": ["(a) Per-benchmark scores", "(b) Leaderboard"],
        "xlabels": ["benchmark", "average score"],
        "ylabel_left": "score",
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    bench_col = next((k for k in ("benchmark", "benchmarks", "task") if k in cols), None)
    if bench_col is None:
        raise ValueError("t12_grouped_bars CSV requires a 'benchmark' column plus method score columns")
    benchmarks = [str(v) for v in cols[bench_col]]
    methods = [{"name": k, "values": [float(x) for x in v]} for k, v in cols.items() if k != bench_col]
    if not methods:
        raise ValueError("t12_grouped_bars CSV must contain at least one method score column")
    board = [{"name": m["name"], "score": style.r_half(float(np.mean(m["values"])), 1)} for m in methods]
    return {"benchmarks": benchmarks, "methods": methods, "leaderboard": board}


def _normalize(d: dict) -> dict:
    if isinstance(d.get("methods"), dict):
        d["methods"] = [{"name": str(k), "values": list(v)} for k, v in d["methods"].items()]
    if isinstance(d.get("leaderboard"), dict):
        d["leaderboard"] = [{"name": str(k), "score": float(v)} for k, v in d["leaderboard"].items()]
    n_b = len(d["benchmarks"])
    if n_b < 1:
        raise ValueError("t12_grouped_bars: 'benchmarks' must be non-empty")
    for m in d["methods"]:
        if "name" not in m or "values" not in m or len(m["values"]) != n_b:
            raise ValueError(f"t12_grouped_bars: each method must have 'name' and {n_b} numeric values")
    for row in d["leaderboard"]:
        if "name" not in row or "score" not in row:
            raise ValueError("t12_grouped_bars: each leaderboard entry requires 'name' and 'score'")
    if len(d["panel_titles"]) != 2 or len(d["xlabels"]) != 2:
        raise ValueError("t12_grouped_bars: 'panel_titles' and 'xlabels' must each have length 2")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Grouped bars (methods x benchmarks) next to a horizontal leaderboard, 1x2 row."""
    d = adapt_data(data)
    REDS, BLUE, INK2, GRAY = style.REDS, style.BLUE, style.INK2, style.GRAY
    stats = {}

    bench = d["benchmarks"]
    methods = d["methods"]
    hi_name = d["highlight_method"]
    baselines = [m["name"] for m in methods if m["name"] != hi_name]

    fig, axes = plt.subplots(1, 2, figsize=style.figsize(2.6), gridspec_kw=dict(wspace=0.33, width_ratios=[1.55, 1]))
    fig.subplots_adjust(left=0.095, right=0.96)
    ax = axes[0]
    x = np.arange(len(bench)); n = len(methods); w = 0.84 / n
    max_bar = max(float(v) for m in methods for v in m["values"])
    for i, m in enumerate(methods):
        xs = x + (i - (n - 1) / 2) * w
        col = BLUE if m["name"] == hi_name else REDS[min(baselines.index(m["name"]), len(REDS) - 1)]
        vals = [float(v) for v in m["values"]]
        ax.bar(xs, vals, w * 0.90, color=col, label=m["name"])
        style.label_values(ax, xs, vals, fmt="{:.1f}", dy=max(1.1, 0.017 * max_bar), fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(bench)
    ax.tick_params(axis="x", length=0); ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(85.0, max_bar * 1.32)); ax.set_ylabel(d["ylabel_left"])
    ax.set_xlabel(d["xlabels"][0])
    ax.set_title(d["panel_titles"][0])
    ax.legend(loc="upper right", fontsize=7, ncol=min(n, 3), columnspacing=0.9, handlelength=1.2)

    ax = axes[1]
    board = {row["name"]: float(row["score"]) for row in d["leaderboard"]}
    names = sorted(board, key=board.get, reverse=True)
    vals = [board[k] for k in names]
    y = np.arange(len(names))
    ax.barh(y, vals, height=0.58, color=[BLUE if k == hi_name else GRAY for k in names])
    for yi, v in zip(y, vals):
        ax.text(v + 0.6, yi, style.fmt_num(v, 1), va="center", fontsize=7, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(63.0, max(vals) * 1.22)); ax.set_xlabel(d["xlabels"][1])
    ax.set_title(d["panel_titles"][1])
    hi_entry = next((m for m in methods if m["name"] == hi_name), methods[-1])
    stats["ours_avg"] = style.r_half(float(np.mean(hi_entry["values"])), 2)
    stats["ours_board"] = board.get(hi_name, vals[0])

    style.align_xlabels(fig, axes)
    stats["row_misalignment_pt"] = style.check_row(fig, axes)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
