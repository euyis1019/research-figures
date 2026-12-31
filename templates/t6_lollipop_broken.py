"""T6 · Lollipop + broken-axis dot plot in one row.
Alignment rule 3: the right side has "ticks + x-label" (two lines), so the left side's
category labels are also two lines (names / grouped dataset), line 2 placed on the right
x-label's baseline. Prints the measured gap (should be 0 pt)."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import numpy as np
import matplotlib.pyplot as plt

DATA_SCHEMA = {
    "lollipop_labels": {"type": "list[str]", "required": True, "desc": "Panel (a) lollipop category names"},
    "lollipop_values": {"type": "list[float]", "required": True, "desc": "Panel (a) lollipop percentages"},
    "lollipop_groups": {"type": "list[dict]", "required": False, "desc": "Line-2 group labels [{label, x}]"},
    "singles_x": {"type": "list[float]", "required": True, "desc": "Panel (b) single-checkpoint x positions"},
    "singles_y": {"type": "list[float]", "required": True, "desc": "Panel (b) single-checkpoint y values"},
    "merges": {"type": "list[dict]", "required": True, "desc": "Panel (b) merges [{span:[a,b], y, role, label}]"},
    "top_ylim": {"type": "list[float]", "required": False, "desc": "Upper broken y-axis limits [lo, hi]"},
    "bot_ylim": {"type": "list[float]", "required": False, "desc": "Lower broken y-axis limits [lo, hi]"},
    "xlim": {"type": "list[float]", "required": False, "desc": "Panel (b) x-axis limits [lo, hi]"},
    "xticks_right": {"type": "list[float]", "required": False, "desc": "Panel (b) x tick positions"},
    "panel_titles": {"type": "list[str]", "required": False, "desc": "Two subplot titles [(a), (b)]"},
    "ylabel_left": {"type": "str", "required": False, "desc": "Panel (a) y-axis label"},
    "ylabel_right": {"type": "str", "required": False, "desc": "Panel (b) shared y-axis label"},
    "xlabel_right": {"type": "str", "required": False, "desc": "Panel (b) x-axis label"},
}


def default_data() -> dict:
    return {
        "lollipop_labels": ["net-1", "net-2", "net-3", "net-4", "net-5"],
        "lollipop_values": [0.0, 1.5, 3.0, 16.0, 20.0],
        "lollipop_groups": [
            {"label": "data-1", "x": 0.0},
            {"label": "data-2", "x": 1.5},
            {"label": "data-3", "x": 3.5},
        ],
        "singles_x": [220, 2200, 2420],
        "singles_y": [23.9, 55.0, 54.8],
        "merges": [
            {"span": [1980, 2200], "y": 56.7, "role": "good", "label": "adjacent"},
            {"span": [220, 2200], "y": 25.3, "role": "bad", "label": "far apart"},
        ],
        "top_ylim": [53.0, 58.6],
        "bot_ylim": [22.0, 27.6],
        "xlim": [0, 2600],
        "xticks_right": [220, 1000, 2000, 2420],
        "panel_titles": ["(a) Stability onset", "(b) Merging checkpoints"],
        "ylabel_left": "training done before stability (%)",
        "ylabel_right": "accuracy (%)",
        "xlabel_right": "training tokens (B)",
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    out = {}
    if "lollipop_labels" in cols and "lollipop_values" in cols:
        out["lollipop_labels"] = [str(v) for v in cols["lollipop_labels"]]
        out["lollipop_values"] = cols["lollipop_values"]
    elif "label" in cols and "value" in cols:
        out["lollipop_labels"] = [str(v) for v in cols["label"]]
        out["lollipop_values"] = cols["value"]
    return out


def _normalize(d: dict) -> dict:
    if len(d["lollipop_labels"]) != len(d["lollipop_values"]) or len(d["lollipop_labels"]) < 1:
        raise ValueError("t6_lollipop_broken: 'lollipop_labels' and 'lollipop_values' must match (>= 1)")
    if len(d["singles_x"]) != len(d["singles_y"]) or len(d["singles_x"]) < 1:
        raise ValueError("t6_lollipop_broken: 'singles_x' and 'singles_y' must match (>= 1)")
    for m in d["merges"]:
        span = m.get("span")
        if not isinstance(span, (list, tuple)) or len(span) != 2 or "y" not in m:
            raise ValueError("t6_lollipop_broken: each merge entry needs 'span' (len 2) and 'y'")
    if len(d["panel_titles"]) != 2:
        raise ValueError("t6_lollipop_broken: 'panel_titles' must contain 2 titles")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Lollipop + broken-axis dot plot in one row."""
    d = adapt_data(data)
    BLUES, RED, BLUE, INK = style.BLUES, style.RED, style.BLUE, style.INK
    stats = {}

    fig = plt.figure(figsize=style.figsize(2.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1], wspace=0.37, hspace=0.12, left=0.10, right=0.965)
    axA = fig.add_subplot(gs[:, 0])
    axT = fig.add_subplot(gs[0, 1]); axL = fig.add_subplot(gs[1, 1], sharex=axT)

    # (a) lollipop
    items = list(zip(d["lollipop_labels"], d["lollipop_values"]))
    x = np.arange(len(items))
    y_max = max(25.0, max(v for _, v in items) * 1.25)
    for xx, (name, v) in zip(x, items):
        axA.plot([xx, xx], [0, v], color=BLUE, lw=2.2, solid_capstyle="butt", zorder=3)
        axA.plot([xx], [v], **style.dot(BLUE, ms=6, zorder=4, clip_on=False))
        axA.text(xx, v + 0.036 * y_max, f"{v:g}%", ha="center", va="bottom", fontsize=7.8, color=INK)
    axA.set_xticks(x); axA.set_xticklabels([n for n, _ in items])      # line 1
    tick_pad = plt.rcParams["xtick.major.pad"] + plt.rcParams["xtick.major.size"]
    axA.tick_params(axis="x", length=0, pad=tick_pad)
    axA.grid(axis="x", visible=False)
    axA.set_xlim(-0.6, len(items) - 0.4); axA.set_ylim(0, y_max)
    axA.set_ylabel(d["ylabel_left"])
    axA.set_title(d["panel_titles"][0])

    # (b) broken y-axis: singles = light dots, merges = dark diamond + bracket over the merged span
    singles = list(zip(d["singles_x"], d["singles_y"]))
    role_color = {"good": BLUES[2], "bad": RED}
    for ax in (axT, axL):
        ax.scatter(*zip(*singles), s=36, color=BLUES[0], edgecolor=INK, linewidth=0.6, zorder=4, label="single checkpoint")
        for m in d["merges"]:
            ta, tb = float(m["span"][0]), float(m["span"][1])
            v = float(m["y"])
            c = role_color.get(m.get("role", "good"), BLUES[2])
            lab = m.get("label", "merged")
            ax.plot([ta, ta, tb, tb], [v - 0.5, v, v, v - 0.5], color=c, lw=1.0, zorder=3)
            ax.scatter([0.5 * (ta + tb)], [v], s=52, marker="D", color=c, edgecolor="white", linewidth=0.9,
                       zorder=5, label=f"merged, {lab}")
    axT.set_ylim(*d["top_ylim"]); axL.set_ylim(*d["bot_ylim"]); axT.set_xlim(*d["xlim"])
    axT.set_yticks([54, 56, 58] if d["top_ylim"] == [53.0, 58.6] else np.linspace(d["top_ylim"][0] + 1, d["top_ylim"][1] - 0.6, 3))
    axL.set_yticks([22, 24, 26] if d["bot_ylim"] == [22.0, 27.6] else np.linspace(d["bot_ylim"][0], d["bot_ylim"][1] - 1.6, 3))
    style.break_marks(axT, axL)
    axL.set_xlabel(d["xlabel_right"])
    axL.set_xticks(d["xticks_right"])
    fig.text(axT.get_position().x0 - 24 / (72 * fig.get_figwidth()),
             0.5 * (axT.get_position().y0 + axL.get_position().y1),
             d["ylabel_right"], rotation=90, ha="center", va="center", fontsize=9)     # shared y-label
    axT.set_title(d["panel_titles"][1])
    axT.legend(loc="upper left", fontsize=6.8)

    label = axL.xaxis.label
    groups = [(g["label"], float(g["x"])) for g in d["lollipop_groups"] if -0.5 <= float(g["x"]) <= len(items) - 0.5]
    texts = [
        axL.annotate(group, (x_center, 0), xycoords=(axA.transData, label),
                     annotation_clip=False, ha="center", va="bottom",
                     fontsize=label.get_fontsize(), color=INK)
        for group, x_center in groups
    ]
    fig.canvas.draw()
    bottom = label.get_window_extent().y0
    gap = max((abs(text.get_window_extent().y0 - bottom) for text in texts), default=0.0)
    stats["text_bottom_gap_pt"] = round(float(gap * 72 / fig.dpi), 2)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
