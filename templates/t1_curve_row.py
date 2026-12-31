"""T1 · 1x3 row of line plots.
(a) noisy iterate + running mean + event line; (b) curves with marked optimum + analytic
terms dashed/dotted; (c) log-log comparison with a reference line."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import numpy as np
import matplotlib.pyplot as plt

DATA_SCHEMA = {
    "steps": {"type": "list[float]", "required": True, "desc": "Panel (a) step axis for noisy iterate"},
    "iterate": {"type": "list[float]", "required": True, "desc": "Panel (a) noisy iterate values"},
    "mean_steps": {"type": "list[float]", "required": True, "desc": "Panel (a) step axis for running mean"},
    "running_mean": {"type": "list[float]", "required": True, "desc": "Panel (a) running mean values"},
    "band_sd": {"type": "float", "required": False, "desc": "Panel (a) stationary sd band half-width"},
    "event_step": {"type": "float", "required": False, "desc": "Panel (a) vertical dashed event step"},
    "event_label": {"type": "str", "required": False, "desc": "Panel (a) event annotation text"},
    "window_W": {"type": "list[float]", "required": True, "desc": "Panel (b) window size axis W"},
    "slow_total": {"type": "list[float]", "required": True, "desc": "Panel (b) slow-drift total curve"},
    "fast_total": {"type": "list[float]", "required": True, "desc": "Panel (b) fast-drift total curve"},
    "gain_curve": {"type": "list[float]", "required": True, "desc": "Panel (b) analytic gain term (dashed)"},
    "lag_curve": {"type": "list[float]", "required": True, "desc": "Panel (b) analytic lag term (dotted)"},
    "ell": {"type": "list[float]", "required": True, "desc": "Panel (c) positive path-length axis"},
    "early_error": {"type": "list[float]", "required": True, "desc": "Panel (c) positive early-window error"},
    "late_error": {"type": "list[float]", "required": True, "desc": "Panel (c) positive late-window error"},
    "ref_error": {"type": "list[float]", "required": True, "desc": "Panel (c) positive reference scaling curve"},
    "panel_titles": {"type": "list[str]", "required": False, "desc": "Three subplot titles [(a), (b), (c)]"},
    "labels": {"type": "dict", "required": False, "desc": "Legend, annotation, and axis label strings"},
}


def default_data() -> dict:
    rng = np.random.default_rng(0)
    T, T0, K = 2600, 1600, 200
    y = np.zeros(T + 1)
    for t_idx in range(T):
        lr = 1.0 if t_idx < T0 else max(0.0, 1 - (t_idx - T0) / (T - T0))
        y[t_idx + 1] = (1 - 0.05 * lr) * y[t_idx] + 0.2 * np.sqrt(lr) * rng.standard_normal()
    ybar = np.convolve(y, np.ones(K) / K, mode="valid")
    t = np.arange(T + 1, dtype=float)
    sd = float(0.2 / np.sqrt(1 - 0.95 ** 2))

    W = np.linspace(1.0, 4000.0, 800)
    tau = 20.0
    gain = -(1.0 - 1.0 / np.maximum(1.0, W / (2.0 * tau)))
    slow_total = gain + (1.0 / 4000.0) * W / 2.0
    fast_total = gain + (1.0 / 800.0) * W / 2.0
    lag = W / 1600.0

    ell = np.logspace(-1, 1, 12)
    early = 0.02 * ell ** 2 + 0.01
    late = 0.002 * ell + 0.006
    ref = 0.02 * ell ** 2

    return io.json_ready({
        "steps": t,
        "iterate": y,
        "mean_steps": t[K - 1:],
        "running_mean": ybar,
        "band_sd": sd,
        "event_step": float(T0),
        "event_label": "LR decay\nstarts",
        "window_W": W,
        "slow_total": slow_total,
        "fast_total": fast_total,
        "gain_curve": gain,
        "lag_curve": lag,
        "ell": ell,
        "early_error": early,
        "late_error": late,
        "ref_error": ref,
        "panel_titles": ["(a) SGD noise", "(b) Drift cost and gain", "(c) Off-path error"],
        "labels": {
            "iterate": "iterate $y_2$",
            "mean": f"{K}-step mean",
            "fast_drift": "fast drift",
            "slow_drift": "slow drift",
            "gain": r"$-\mathbb{E}\mathcal{D}$",
            "lag": r"$\mathbb{E}\mathcal{A}$",
            "ref": r"$\kappa\ell^2/24$",
            "early": "early window",
            "late": "late window",
            "xlabels": ["step", "window $W$ (steps)", r"path length $\ell$"],
            "ylabels": ["flat hill coordinate $y_2$", r"$L(\bar\theta)-L(\theta_K)$", "distance from the path"],
        },
    })


def _normalize(d: dict) -> dict:
    if len(d["steps"]) != len(d["iterate"]) or len(d["steps"]) < 2:
        raise ValueError("t1_curve_row: 'steps' and 'iterate' must match in length (>= 2)")
    if len(d["mean_steps"]) != len(d["running_mean"]) or len(d["mean_steps"]) < 2:
        raise ValueError("t1_curve_row: 'mean_steps' and 'running_mean' must match in length (>= 2)")
    n_w = len(d["window_W"])
    if n_w < 2 or any(len(d[k]) != n_w for k in ("slow_total", "fast_total", "gain_curve", "lag_curve")):
        raise ValueError("t1_curve_row: panel (b) arrays must all match len(window_W) >= 2")
    n_e = len(d["ell"])
    if n_e < 2 or any(len(d[k]) != n_e for k in ("early_error", "late_error", "ref_error")):
        raise ValueError("t1_curve_row: panel (c) arrays must all match len(ell) >= 2")
    for k in ("ell", "early_error", "late_error", "ref_error"):
        if np.any(np.asarray(d[k], dtype=float) <= 0):
            raise ValueError(f"t1_curve_row: '{k}' must contain strictly positive values for log-log plot")
    if len(d["panel_titles"]) != 3:
        raise ValueError("t1_curve_row: 'panel_titles' must contain 3 titles")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def draw(data=None):
    """1x3 row of line plots."""
    d = adapt_data(data)
    REDS, BLUES, INK, INK2 = style.REDS, style.BLUES, style.INK, style.INK2
    lbl = d["labels"]
    stats = {}

    fig, axes = plt.subplots(1, 3, figsize=style.figsize(2.4), gridspec_kw=dict(wspace=0.46))
    fig.subplots_adjust(left=0.1, right=0.96)

    # (a) iterate (light) + mean (dark) from the same family-pair; event = INK2 short dash + bb() label
    ax = axes[0]
    t = np.asarray(d["steps"], dtype=float)
    y = np.asarray(d["iterate"], dtype=float)
    t_bar = np.asarray(d["mean_steps"], dtype=float)
    ybar = np.asarray(d["running_mean"], dtype=float)
    sd = float(d["band_sd"])
    T0 = float(d["event_step"])
    T_max = float(t[-1])

    band_alpha = 0.85 if style.THEME["name"] == "white" else 0.55
    ax.axhspan(-sd, sd, color=style.THEME["band"], alpha=band_alpha, lw=0)
    ax.plot(t, y, color=REDS[0], lw=0.7, label=lbl["iterate"])
    ax.plot(t_bar, ybar, color=BLUES[2], lw=1.4, label=lbl["mean"])
    ax.axvline(T0, color=INK2, lw=0.8, ls=style.DASH_S)
    ax.text(T0 + 0.035 * T_max, 2.35, d["event_label"], ha="left", va="top",
            fontsize=7, color=INK2, bbox=style.bb())
    ax.set_xlim(float(t[0]), T_max)
    y_lo = min(-4.1, float(np.min(y)) - 0.5)
    y_hi = max(3.0, float(np.max(y)) + 0.5)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel(lbl["xlabels"][0]); ax.set_ylabel(lbl["ylabels"][0])
    ax.set_title(d["panel_titles"][0])
    ax.legend(loc="lower left", fontsize=7, framealpha=0.92)
    mask_y = (t >= 400) & (t < T0)
    mask_bar = (t_bar >= 400) & (t_bar < T0)
    stats["a_sd_iterate"] = float(y[mask_y].std() if mask_y.any() else y.std())
    stats["a_sd_mean"] = float(ybar[mask_bar].std() if mask_bar.any() else ybar.std())

    # (b) total = gain + lag; optimum = white-edged dot; components in INK2 dash / dot.
    ax = axes[1]
    W = np.asarray(d["window_W"], dtype=float)
    slow_tot = np.asarray(d["slow_total"], dtype=float)
    fast_tot = np.asarray(d["fast_total"], dtype=float)
    gain = np.asarray(d["gain_curve"], dtype=float)
    lag = np.asarray(d["lag_curve"], dtype=float)
    for key, tot, col in [("slow", slow_tot, BLUES[1]), ("fast", fast_tot, REDS[1])]:
        ax.plot(W, tot, color=col)
        i = int(np.argmin(tot))
        ax.plot(W[i], tot[i], **style.dot(col, ms=5.5))
        stats[f"b_optW_{key}"] = float(W[i])
    ax.plot(W, gain, color=INK2, lw=0.9, ls=style.DASH_S)
    ax.plot(W, lag, color=INK2, lw=0.9, ls=style.DOT)
    ax.axhline(0, color=INK, lw=0.7)
    lab = dict(fontsize=7, bbox=style.bb())
    W_max = float(W[-1])
    ax.text(0.5975 * W_max, 0.49, lbl["fast_drift"], color=REDS[2], ha="left", va="top", **lab)
    ax.text(0.4225 * W_max, -0.42, lbl["slow_drift"], color=BLUES[2], ha="left", va="bottom", **lab)
    ax.text(0.97 * W_max, -0.93, lbl["gain"], color=INK2, ha="right", va="bottom", **lab)
    ax.text(0.2125 * W_max, 1.66, lbl["lag"], color=INK2, ha="right", va="top", **lab)
    ax.set_xlim(0.0, W_max)
    ax.set_ylim(min(-1.16, float(np.min(gain)) - 0.15), max(2.64, float(np.max(lag)) + 0.15))
    ax.set_xticks([0, W_max / 2.0, W_max])
    ax.set_xlabel(lbl["xlabels"][1]); ax.set_ylabel(lbl["ylabels"][1])
    ax.set_title(d["panel_titles"][1])

    # (c) log-log, line+marker series, theory in INK2 dashed
    ax = axes[2]
    ell = np.asarray(d["ell"], dtype=float)
    early = np.asarray(d["early_error"], dtype=float)
    late = np.asarray(d["late_error"], dtype=float)
    ref = np.asarray(d["ref_error"], dtype=float)
    ax.plot(ell, ref, color=INK2, lw=1.0, ls=style.DASH_S, label=lbl["ref"])
    ax.plot(ell, early, "-o", color=REDS[1], ms=3.2, mec="white", mew=0.5, lw=1.5, label=lbl["early"])
    ax.plot(ell, late, "-s", color=BLUES[1], ms=3.2, mec="white", mew=0.5, lw=1.5, label=lbl["late"])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(min(1.3e-4, float(min(early.min(), late.min(), ref.min())) * 0.6),
                max(3.8, float(max(early.max(), late.max(), ref.max())) * 1.8))
    ax.set_xlim(min(0.08, float(ell.min()) * 0.8), max(13.0, float(ell.max()) * 1.3))
    ax.set_xlabel(lbl["xlabels"][2]); ax.set_ylabel(lbl["ylabels"][2])
    ax.set_title(d["panel_titles"][2])
    ax.minorticks_off()
    ax.legend(loc="upper left", fontsize=7)

    style.align_xlabels(fig, axes)
    stats["row_misalignment_pt"] = style.check_row(fig, axes)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
