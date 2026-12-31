"""T10 · Closed-form curve vs. simulation, single panel.
Theory = INK2 dashed line; simulation = BLUES[1] dots with white edge and thin error bars
(no caps); limiting values = DASH_S reference lines, labelled in the family's dark shade
with bb(). A point that cannot sit on a log axis (x = 0) is drawn at the left edge and says so.
Records the worst theory-vs-simulation gap in STATS."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import numpy as np
import matplotlib.pyplot as plt

DATA_SCHEMA = {
    "ratios": {"type": "list[float]", "required": True, "desc": "Drift-to-noise ratios q (0 plotted at zero_plot_x)"},
    "sim_mean": {"type": "list[float]", "required": True, "desc": "Simulation mean cosine values"},
    "sim_std": {"type": "list[float]", "required": True, "desc": "Simulation standard deviations (>= 0)"},
    "dim": {"type": "int", "required": False, "desc": "Dimension shown in legend label"},
    "zero_plot_x": {"type": "float", "required": False, "desc": "Left-edge x position for q=0 on log axis"},
    "theory_label": {"type": "str", "required": False, "desc": "Legend label for closed-form theory curve"},
    "sim_label": {"type": "str", "required": False, "desc": "Legend label for simulation points"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "annotations": {"type": "dict", "required": False, "desc": "Text callouts: pure_noise, pure_drift, zero_note"},
}


def default_data() -> dict:
    rng = np.random.default_rng(0)
    D, n = 2000, 24
    ratios = np.array([0, 0.1, 0.3, 1, 2, 3, 10, 30, 100], dtype=float)
    means, stds = [], []
    for q in ratios:
        d = np.zeros(D); d[0] = np.sqrt(q * D)
        pts = np.cumsum(np.tile(d, (n, 1)), axis=0) + rng.standard_normal((n, D))
        dl = np.diff(pts, axis=0)
        c = [dl[i] @ dl[i + 1] / np.linalg.norm(dl[i]) / np.linalg.norm(dl[i + 1]) for i in range(len(dl) - 1)]
        means.append(float(np.mean(c)))
        stds.append(float(np.std(c)))
    return io.json_ready({
        "ratios": ratios,
        "sim_mean": means,
        "sim_std": stds,
        "dim": D,
        "zero_plot_x": 0.01,
        "theory_label": r"theory: $(q-1)/(q+2)$",
        "sim_label": f"simulation ({D} dimensions)",
        "xlabel": r"drift-to-noise ratio $q$",
        "ylabel": r"$\cos(\Delta_i,\Delta_{i+1})$",
        "annotations": {
            "pure_noise": "pure noise: $-1/2$",
            "pure_drift": "pure drift: $1$",
            "zero_note": r"$q=0$ shown at $0.01$",
        },
    })


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    out = {}
    for k in ("ratios", "ratio", "q"):
        if k in cols:
            out["ratios"] = cols[k]
            break
    for k in ("sim_mean", "mean"):
        if k in cols:
            out["sim_mean"] = cols[k]
            break
    for k in ("sim_std", "std"):
        if k in cols:
            out["sim_std"] = cols[k]
            break
    return out


def _normalize(d: dict) -> dict:
    n = len(d["ratios"])
    if n < 2 or len(d["sim_mean"]) != n or len(d["sim_std"]) != n:
        raise ValueError("t10_theory_vs_sim: 'ratios', 'sim_mean', and 'sim_std' must match in length (>= 2)")
    if np.any(np.asarray(d["sim_std"], dtype=float) < 0):
        raise ValueError("t10_theory_vs_sim: 'sim_std' values must be non-negative")
    if float(d["zero_plot_x"]) <= 0:
        raise ValueError("t10_theory_vs_sim: 'zero_plot_x' must be strictly positive")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Closed-form curve vs. simulation, single panel."""
    d = adapt_data(data)
    REDS, BLUES, INK, INK2 = style.REDS, style.BLUES, style.INK, style.INK2
    stats = {}

    ratios = np.asarray(d["ratios"], dtype=float)
    sim_mean = np.asarray(d["sim_mean"], dtype=float)
    sim_std = np.asarray(d["sim_std"], dtype=float)
    z_x = float(d["zero_plot_x"])
    qq = np.logspace(np.log10(z_x), max(2.2, np.log10(max(ratios.max(), 10.0)) + 0.2), 300)

    fig, ax = plt.subplots(figsize=style.figsize(3.2) if style.VENUE else (4.8, 3.2))
    ax.axhline(1, color=INK2, lw=0.8, ls=style.DASH_S); ax.axhline(-0.5, color=INK2, lw=0.8, ls=style.DASH_S)
    ax.axhline(0, color=INK, lw=0.6)
    ax.plot(qq, (qq - 1) / (qq + 2), color=INK2, lw=1.0, ls=style.DASH, label=d["theory_label"])
    x = np.where(ratios <= 0, z_x, ratios)
    ax.errorbar(x, sim_mean, yerr=sim_std, fmt="o", color=BLUES[1], ms=4.5, mec="white", mew=0.8,
                elinewidth=0.8, capsize=0, label=d["sim_label"])
    ann = d["annotations"]
    ax.text(0.12, -0.54, ann["pure_noise"], fontsize=7, color=REDS[2], ha="left", va="top", bbox=style.bb())
    ax.text(z_x * 1.2, 0.97, ann["pure_drift"], fontsize=7, color=BLUES[2], ha="left", va="top", bbox=style.bb())
    ax.text(z_x * 1.2, 0.04, ann["zero_note"], fontsize=6.6, color=INK2, ha="left", va="bottom",
            bbox=style.bb())
    ax.set_xscale("log"); ax.set_xlim(z_x * 0.8, max(160.0, float(ratios.max()) * 1.6)); ax.set_ylim(-0.7, 1.1)
    ax.minorticks_off()
    ax.set_xlabel(d["xlabel"])
    ax.set_ylabel(d["ylabel"])
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.13), fontsize=6.8)
    stats["max_abs_err"] = round(float(np.max(np.abs(sim_mean - (ratios - 1) / (ratios + 2)))), 3)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
