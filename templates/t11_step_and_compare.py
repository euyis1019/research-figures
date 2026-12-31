"""T11 · Step-function schematic next to a log-log method comparison, 1x2 row.
(a) ax.step(where="post") in a light-to-dark family = small-to-large K; the continuous
counterpart is a RED dashed line. (b) line series with white-edged small markers; the
reference law is an INK2 dotted line; y axis moved right because its meaning differs from (a).
Both panels have x-labels, aligned with align_xlabels + check_row (must print 0)."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import numpy as np
import matplotlib.pyplot as plt

DATA_SCHEMA = {
    "step_Ks": {"type": "list[int]", "required": True, "desc": "Panel (a) checkpoint counts K for step schedules (>= 2)"},
    "Ks": {"type": "list[float]", "required": True, "desc": "Panel (b) positive checkpoint counts K (log2 x-axis)"},
    "avg_residual": {"type": "list[float]", "required": True, "desc": "Panel (b) positive uniform-average residuals"},
    "stair_residual": {"type": "list[float]", "required": True, "desc": "Panel (b) positive staircase residuals"},
    "linear_residual": {"type": "list[float]", "required": True, "desc": "Panel (b) positive linear-decay residuals"},
    "panel_titles": {"type": "list[str]", "required": False, "desc": "Two subplot titles [(a), (b)]"},
    "xlabels": {"type": "list[str]", "required": False, "desc": "Two x-axis labels [(a), (b)]"},
    "ylabels": {"type": "list[str]", "required": False, "desc": "Two y-axis labels [(a), (b)]"},
    "series_labels": {"type": "dict", "required": False, "desc": "Legend labels for linear, ref, avg, stair"},
}


def default_data() -> dict:
    Ks = np.array([1, 2, 3, 4, 6, 8, 12, 16], dtype=float)
    rng = np.random.default_rng(1)
    avg = 1.0 / Ks * np.exp(0.03 * rng.standard_normal(len(Ks)))
    stair = np.minimum(1.0, 1.15 / Ks ** 0.8)
    lin = np.minimum(1.0, 0.42 / np.sqrt(Ks - 0.999))
    lin[0] = 1.0
    return io.json_ready({
        "step_Ks": [2, 4, 8],
        "Ks": Ks,
        "avg_residual": avg,
        "stair_residual": stair,
        "linear_residual": lin,
        "panel_titles": ["(a) Equivalent schedule", "(b) Residual by method"],
        "xlabels": ["position in the window", "number of checkpoints $K$"],
        "ylabels": [r"equivalent LR $/\,\eta$", r"residual $/\,G$"],
        "series_labels": {
            "linear": "linear decay to 0",
            "ref": "$1/K$",
            "avg": "average of $K$",
            "stair": "staircase",
        },
    })


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    out = {}
    for k in ("Ks", "K"):
        if k in cols:
            out["Ks"] = cols[k]
            break
    for dst, aliases in (
        ("avg_residual", ("avg_residual", "avg")),
        ("stair_residual", ("stair_residual", "stair")),
        ("linear_residual", ("linear_residual", "linear")),
    ):
        for a in aliases:
            if a in cols:
                out[dst] = cols[a]
                break
    return out


def _normalize(d: dict) -> dict:
    if any(int(k) < 2 for k in d["step_Ks"]):
        raise ValueError("t11_step_and_compare: all 'step_Ks' must be >= 2")
    n = len(d["Ks"])
    if n < 2 or any(len(d[k]) != n for k in ("avg_residual", "stair_residual", "linear_residual")):
        raise ValueError("t11_step_and_compare: 'Ks' and residual arrays must match in length (>= 2)")
    for k in ("Ks", "avg_residual", "stair_residual", "linear_residual"):
        if np.any(np.asarray(d[k], dtype=float) <= 0):
            raise ValueError(f"t11_step_and_compare: '{k}' must contain strictly positive values")
    if len(d["panel_titles"]) != 2 or len(d["xlabels"]) != 2 or len(d["ylabels"]) != 2:
        raise ValueError("t11_step_and_compare: 'panel_titles', 'xlabels', 'ylabels' must each have length 2")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Step-function schematic next to a log-log method comparison, 1x2 row."""
    d = adapt_data(data)
    REDS, BLUES, INK2, GRAY = style.REDS, style.BLUES, style.INK2, style.GRAY
    sl = d["series_labels"]
    stats = {}

    fig, axes = plt.subplots(1, 2, figsize=style.figsize(2.5), gridspec_kw=dict(wspace=0.21))
    # (a) equivalent LR of a uniform average of K checkpoints
    ax = axes[0]
    u = np.linspace(0, 0.9999, 801)
    for idx, K in enumerate(d["step_Ks"]):
        col = BLUES[min(idx, len(BLUES) - 1)]
        tk = np.linspace(0, 1, int(K))
        ax.step(u, [np.sum(tk > x) / K for x in u], where="post", color=col, lw=1.5, label="average, $K=%d$" % int(K))
    ax.plot(u, 1 - u, color=REDS[1], lw=1.4, ls=style.DASH, label=sl["linear"])
    ax.set_xlim(0, 1); ax.set_ylim(-0.03, 1.08)
    ax.set_xlabel(d["xlabels"][0]); ax.set_ylabel(d["ylabels"][0])
    ax.set_title(d["panel_titles"][0])
    ax.legend(loc="upper right", fontsize=7)

    # (b) residuals: ~1/K, lagging variant, and ~1/sqrt(K)
    ax = axes[1]
    Ks = np.asarray(d["Ks"], dtype=float)
    avg = np.asarray(d["avg_residual"], dtype=float)
    stair = np.asarray(d["stair_residual"], dtype=float)
    lin = np.asarray(d["linear_residual"], dtype=float)
    ax.plot(Ks, 1.0 / Ks, color=INK2, lw=1.0, ls=style.DOT, label=sl["ref"])
    ax.plot(Ks, avg, "-o", color=BLUES[1], ms=3.6, mec="white", mew=0.6, lw=1.5, label=sl["avg"])
    ax.plot(Ks, stair, "-s", color=GRAY, ms=3.6, mec="white", mew=0.6, lw=1.3, label=sl["stair"])
    ax.plot(Ks, lin, "-^", color=REDS[1], ms=3.6, mec="white", mew=0.6, lw=1.3, label=sl["linear"])
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ks); ax.set_xticklabels([f"{int(k)}" if float(k).is_integer() else f"{k:g}" for k in Ks])
    ax.minorticks_off()
    ax.set_yscale("log")
    ax.set_ylim(min(0.025, float(min(avg.min(), stair.min(), lin.min())) * 0.6),
                max(1.35, float(max(avg.max(), stair.max(), lin.max())) * 1.35))
    ax.minorticks_off()
    ax.set_xlabel(d["xlabels"][1])
    ax.set_ylabel(d["ylabels"][1])
    ax.yaxis.set_label_position("right"); ax.yaxis.tick_right()
    ax.spines["right"].set_visible(True); ax.spines["left"].set_visible(style.THEME["spines_top_right"])
    ax.set_title(d["panel_titles"][1])
    ax.legend(loc="lower left", fontsize=7)
    stats[f"K={int(Ks[-1])} avg/stair/linear"] = tuple(round(float(v[-1]), 3) for v in (avg, stair, lin))

    style.align_xlabels(fig, axes)
    stats["row_misalignment_pt"] = style.check_row(fig, axes)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
