"""T52 · Focus+context peak-highlighted KDE curves with grouped trend bars and violin band
(exact Image 2 grammar). Uses figkit.charts.peak_kde_curves(), grouped_trend_bars(), and
grouped_violin_band() on a clean 2-row GridSpec:
  (a) 10 multi-family KDE curves (Scaling / Training / Architecture) with faded full tails,
      bold filled peak windows, dotted peak drops, black-edged peak markers & grouped legend;
  (b) 3-group pastel columns with narrow bars, bar-top diamonds & dashed intra-group trend;
  (c) 3-group pastel columns with pure-NumPy KDE violins, white-cased medians & 24-42% band."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "x_grid": {"type": "list[float]", "required": True, "desc": "Shared x grid for panel (a) KDE curves"},
    "curves": {"type": "list[dict]", "required": True, "desc": "KDE curve dicts [{label, group, color, y}]"},
    "bar_groups": {"type": "list[dict]", "required": True, "desc": "Panel (b) group dicts [{name, labels, values, colors}]"},
    "violin_groups": {"type": "list[dict]", "required": True, "desc": "Panel (c) group dicts [{name, labels, samples, colors}]"},
    "band_range": {"type": "list[float]", "required": False, "desc": "Highlight band [lo, hi] for panel (c)"},
    "band_label": {"type": "str", "required": False, "desc": "Highlight band label for panel (c)"},
    "titles": {"type": "list[str]", "required": False, "desc": "3 panel titles [(a), (b), (c)]"},
    "xlabel_a": {"type": "str", "required": False, "desc": "X-axis label for panel (a)"},
    "ylabel_a": {"type": "str", "required": False, "desc": "Y-axis label for panel (a)"},
    "ylabel_b": {"type": "str", "required": False, "desc": "Y-axis label for panel (b)"},
    "ylabel_c": {"type": "str", "required": False, "desc": "Y-axis label for panel (c)"},
}


def _skew_kde(x, mu, sig, peak_h, tail_amp=0.18):
    """Smooth normalized-style unimodal density with soft long tails across [0, 1]."""
    core = np.exp(-0.5 * ((x - mu) / sig) ** 2)
    tail_l = tail_amp * np.exp(-0.5 * ((x - (mu - 0.20)) / (sig * 1.9)) ** 2)
    tail_r = 0.65 * tail_amp * np.exp(-0.5 * ((x - (mu + 0.16)) / (sig * 1.6)) ** 2)
    y = core + tail_l + tail_r
    return peak_h * y / float(y.max())


def default_data() -> dict:
    rng = np.random.default_rng(43)
    x_grid = np.linspace(0.0, 1.0, 280)

    c_scale = ["#93c5fd", "#60a5fa", "#3b82f6", "#2563eb", "#1e3a8a"]
    c_train = ["#f97316", "#dc2626"]
    c_arch = ["#86efac", "#22c55e", "#15803d"]

    r5 = lambda a: io.json_ready(np.round(a, 5))
    curves = [
        {"label": "Coder-0.5B", "group": "Scaling", "color": c_scale[0], "y": r5(_skew_kde(x_grid, 0.59, 0.092, 2.55))},
        {"label": "Coder-1.5B", "group": "Scaling", "color": c_scale[1], "y": r5(_skew_kde(x_grid, 0.56, 0.086, 2.85))},
        {"label": "Coder-3B",   "group": "Scaling", "color": c_scale[2], "y": r5(_skew_kde(x_grid, 0.64, 0.080, 3.20))},
        {"label": "Coder-7B",   "group": "Scaling", "color": c_scale[3], "y": r5(_skew_kde(x_grid, 0.69, 0.076, 3.65))},
        {"label": "Coder-14B",  "group": "Scaling", "color": c_scale[4], "y": r5(_skew_kde(x_grid, 0.53, 0.074, 3.95))},
        {"label": "Inst-7B",    "group": "Training", "color": c_train[0], "y": r5(_skew_kde(x_grid, 0.73, 0.082, 3.35))},
        {"label": "Base-7B",    "group": "Training", "color": c_train[1], "y": r5(_skew_kde(x_grid, 0.81, 0.086, 2.75))},
        {"label": "DS-Coder",   "group": "Architecture", "color": c_arch[0], "y": r5(_skew_kde(x_grid, 0.66, 0.084, 2.95))},
        {"label": "CodeLlama",  "group": "Architecture", "color": c_arch[1], "y": r5(_skew_kde(x_grid, 0.76, 0.080, 3.10))},
        {"label": "Llama-2",    "group": "Architecture", "color": c_arch[2], "y": r5(_skew_kde(x_grid, 0.51, 0.088, 2.40))},
    ]

    l_scale = ["0.5B", "1.5B", "3B", "7B", "14B"]
    l_train = ["Inst", "Base"]
    l_arch = ["DSC", "CLm", "Lm2"]

    bar_groups = [
        {"name": "Scaling", "labels": l_scale, "values": [0.27, 0.32, 0.51, 0.54, 0.72], "colors": c_scale},
        {"name": "Training", "labels": l_train, "values": [0.54, 0.45], "colors": c_train},
        {"name": "Arch.", "labels": l_arch, "values": [0.53, 0.31, 0.41], "colors": c_arch},
    ]

    def _vsample(med, sd):
        return r5(np.clip(rng.normal(med, sd, 90), 0.06, 0.76))

    violin_groups = [
        {
            "name": "Scaling", "labels": l_scale, "colors": c_scale,
            "samples": [_vsample(0.37, 0.11), _vsample(0.35, 0.10), _vsample(0.33, 0.09),
                        _vsample(0.31, 0.08), _vsample(0.28, 0.08)],
        },
        {
            "name": "Training", "labels": l_train, "colors": c_train,
            "samples": [_vsample(0.31, 0.09), _vsample(0.39, 0.10)],
        },
        {
            "name": "Arch.", "labels": l_arch, "colors": c_arch,
            "samples": [_vsample(0.34, 0.09), _vsample(0.38, 0.11), _vsample(0.26, 0.09)],
        },
    ]

    return {
        "x_grid": r5(x_grid),
        "curves": curves,
        "bar_groups": bar_groups,
        "violin_groups": violin_groups,
        "band_range": [0.24, 0.42],
        "band_label": "24–42%",
        "titles": [
            r"(a) Normalized FJC Distribution ($\mathrm{FJC} > 0$)",
            "(b) FJC Existence Rate",
            "(c) Normalized Brewing Duration",
        ],
        "xlabel_a": "Normalized Layer Depth",
        "ylabel_a": "Density",
        "ylabel_b": "Existence Rate",
        "ylabel_c": "Brewing Duration",
    }


def _normalize(d: dict) -> dict:
    nx = len(d["x_grid"])
    if nx < 4:
        raise ValueError("x_grid must contain at least 4 points")
    for idx, c in enumerate(d["curves"]):
        if "y" not in c or len(c["y"]) != nx:
            raise ValueError(f"curves[{idx}].y length must match x_grid ({nx})")
    for idx, bg in enumerate(d["bar_groups"]):
        if len(bg.get("labels", [])) == 0 or len(bg["labels"]) != len(bg.get("values", [])):
            raise ValueError(f"bar_groups[{idx}] labels and values must have equal non-zero length")
    for idx, vg in enumerate(d["violin_groups"]):
        if len(vg.get("labels", [])) == 0 or len(vg["labels"]) != len(vg.get("samples", [])):
            raise ValueError(f"violin_groups[{idx}] labels and samples must have equal non-zero length")
    if d.get("titles") is not None and len(d["titles"]) != 3:
        raise ValueError("titles must contain 3 panel titles")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def draw(data=None):
    """Focus+context peak KDE curves above grouped trend bars and grouped violin band."""
    d = adapt_data(data)
    x_grid = np.asarray(d["x_grid"], dtype=float)
    curves = [dict(c, y=np.asarray(c["y"], dtype=float)) for c in d["curves"]]

    tints = [style.PALE_BLUE, style.PALE_ORANGE, style.PALE_TEAL]
    bar_groups = [
        dict(g, tint=g.get("tint") or tints[i % len(tints)])
        for i, g in enumerate(d["bar_groups"])
    ]
    violin_groups = [
        dict(
            g,
            tint=g.get("tint") or tints[i % len(tints)],
            samples=[np.asarray(s, dtype=float) for s in g["samples"]],
        )
        for i, g in enumerate(d["violin_groups"])
    ]
    br = d.get("band_range")
    band_range = None if br is None else (float(br[0]), float(br[1]))
    titles = d.get("titles") or [
        r"(a) Normalized FJC Distribution ($\mathrm{FJC} > 0$)",
        "(b) FJC Existence Rate",
        "(c) Normalized Brewing Duration",
    ]

    w = style.venue_width()
    fig = plt.figure(figsize=(w, round(w * 0.86, 2)))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.34, wspace=0.25)
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.11, top=0.94)

    ax_a = fig.add_subplot(gs[0, :])
    res_a = charts.peak_kde_curves(
        ax_a,
        x_grid,
        curves,
        focus_halfwidth=0.10,
        tail_alpha=0.36,
        tail_lw=0.9,
        core_lw=2.2,
        fill_alpha=0.16,
        show_peak_dots=True,
        show_drop_lines=True,
        legend_groups=True,
        xlabel=d["xlabel_a"],
        ylabel=d["ylabel_a"],
        fontsize=7.2,
    )
    ax_a.set_title(titles[0])

    ax_b = fig.add_subplot(gs[1, 0])
    res_b = charts.grouped_trend_bars(
        ax_b,
        bar_groups,
        bar_width=0.52,
        group_gap=0.85,
        show_diamonds=True,
        show_trend=True,
        fmt_pct=True,
        ylabel=d["ylabel_b"],
        ylim=(0.0, 0.96),
        fontsize=6.6,
    )
    ax_b.set_title(titles[1])

    ax_c = fig.add_subplot(gs[1, 1])
    res_c = charts.grouped_violin_band(
        ax_c,
        violin_groups,
        band_range=band_range,
        band_label=d.get("band_label", "24–42%"),
        width=0.68,
        group_gap=0.85,
        ylabel=d["ylabel_c"],
        ylim=(0.0, 0.88),
        fontsize=6.6,
    )
    ax_c.set_title(titles[2])

    stats = {
        "n_kde_curves": len(res_a["peaks"]),
        "max_fjc_rate": style.r_half(float(res_b["values"].max()), 2),
        "median_duration_range": [min(res_c["medians"]), max(res_c["medians"])],
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
