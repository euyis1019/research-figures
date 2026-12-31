"""T7 · LR-schedule schematic.
Main run = INK solid, alternative = RED dashed, "no decay" = INK dotted, merge window = BLUES[0]
axvspan. A dedicated band above the curves keeps legends clear. Panels share y; the right panel hides its y tick labels."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

DATA_SCHEMA = {
    "warmup": {"type": "float", "required": True, "desc": "Linear warmup fraction in (0, 1)"},
    "fork_starts": {"type": "list[float]", "required": True, "desc": "Panel (a) intermediate evaluation progress points"},
    "fork_len": {"type": "float", "required": True, "desc": "Panel (a) forked decay duration"},
    "merge_len": {"type": "float", "required": True, "desc": "Panel (a) merge window width before each fork"},
    "release_decay_start": {"type": "float", "required": True, "desc": "Panel (b) release decay start fraction in (0, 1)"},
    "panel_titles": {"type": "list[str]", "required": False, "desc": "Two subplot titles [(a), (b)]"},
    "xlabel": {"type": "str", "required": False, "desc": "Shared x-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Left panel y-axis label"},
    "legend_left": {"type": "list[str]", "required": False, "desc": "Three legend labels for panel (a)"},
    "legend_right": {"type": "list[str]", "required": False, "desc": "Three legend labels for panel (b)"},
}


def default_data() -> dict:
    return {
        "warmup": 0.03,
        "fork_starts": [0.30, 0.55, 0.80],
        "fork_len": 0.08,
        "merge_len": 0.08,
        "release_decay_start": 0.85,
        "panel_titles": ["(a) Intermediate checkpoints", "(b) Model release"],
        "xlabel": "training progress",
        "ylabel": "learning rate (relative)",
        "legend_left": ["main run (constant LR)", "forked decay (extra compute)", "merge window (free)"],
        "legend_right": ["WSD: decay before release", "WSM: no decay", "WSM: merge window"],
    }


def _normalize(d: dict) -> dict:
    if not (0.0 < float(d["warmup"]) < 1.0):
        raise ValueError("t7_schedule: 'warmup' must lie in (0, 1)")
    if not (0.0 < float(d["release_decay_start"]) < 1.0):
        raise ValueError("t7_schedule: 'release_decay_start' must lie in (0, 1)")
    if float(d["fork_len"]) <= 0.0 or float(d["merge_len"]) <= 0.0:
        raise ValueError("t7_schedule: 'fork_len' and 'merge_len' must be positive")
    if len(d["panel_titles"]) != 2 or len(d["legend_left"]) != 3 or len(d["legend_right"]) != 3:
        raise ValueError("t7_schedule: 'panel_titles' (len 2) and legends (len 3) must match expected lengths")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def draw(data=None):
    """LR-schedule schematic."""
    d = adapt_data(data)
    RED, BLUES, INK = style.RED, style.BLUES, style.INK
    stats = {}
    SPAN = dict(color=BLUES[0], alpha=0.35, lw=0)

    fig, axes = plt.subplots(1, 2, figsize=style.figsize(2.5), sharey=True, gridspec_kw=dict(wspace=0.2))
    x = np.linspace(0, 1, 400)
    wu = float(d["warmup"])
    const = np.minimum(1.0, x / wu)

    ax = axes[0]
    ax.plot(x, const, color=INK, lw=1.8, zorder=3)
    fork_len = float(d["fork_len"])
    merge_len = float(d["merge_len"])
    for f in d["fork_starts"]:                                   # forked decays + merge windows
        f = float(f)
        ax.axvspan(max(0.0, f - merge_len), f, **SPAN)
        ax.plot([f, min(1.0, f + fork_len)], [1, 0], color=RED, lw=1.6, ls=(0, (5, 2.5)), zorder=3)
    ax.set_title(d["panel_titles"][0])
    ax.set_ylabel(d["ylabel"])
    ll = d["legend_left"]
    ax.legend(handles=[Line2D([], [], color=INK, lw=1.8, label=ll[0]),
                       Line2D([], [], color=RED, lw=1.6, ls=(0, (5, 2.5)), label=ll[1]),
                       Patch(**SPAN, label=ll[2])], loc="upper left", fontsize=7)

    ax = axes[1]
    t0 = float(d["release_decay_start"])
    wsd = np.where(x < t0, const, 1 - (x - t0) / (1 - t0))
    ax.axvspan(t0, 1.0, **SPAN)
    ax.plot(x, wsd, color=RED, lw=1.8, zorder=3)
    ax.plot(x, const, color=INK, lw=1.8, ls=(0, (1, 1.5)), zorder=4)
    ax.set_title(d["panel_titles"][1])
    ax.tick_params(labelleft=False)
    lr_leg = d["legend_right"]
    ax.legend(handles=[Line2D([], [], color=RED, lw=1.8, label=lr_leg[0]),
                       Line2D([], [], color=INK, lw=1.8, ls=(0, (1, 1.5)), label=lr_leg[1]),
                       Patch(**SPAN, label=lr_leg[2])], loc="upper left", fontsize=7)

    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(-0.04, 1.57); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel(d["xlabel"])
    stats["release_decay_start"] = t0
    style.align_xlabels(fig, axes)
    stats["row_misalignment_pt"] = style.check_row(fig, axes)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
