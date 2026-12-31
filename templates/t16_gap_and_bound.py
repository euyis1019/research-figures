"""T16 · Stacked positive components beside an independent distance bound.
Panel (a) decomposes a positive loss gap into sampling and residual error; panel (b) plots
an independent lower bound on distance after reweighting with the unattainable zone shaded."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import io


DATA_SCHEMA = {
    "rate": {"type": "list[float]", "required": True, "desc": "Positive sweep x values (e.g., learning-rate multiples)"},
    "sampling": {"type": "list[float]", "required": True, "desc": "Nonnegative sampling-error component (millinats)"},
    "residual": {"type": "list[float]", "required": True, "desc": "Nonnegative residual-error component (millinats)"},
    "parallel": {"type": "list[float]", "required": True, "desc": "In-span distance component matching rate"},
    "normal": {"type": "list[float]", "required": True, "desc": "Fixed orthogonal distance component matching rate"},
    "reweight_factor": {"type": "float", "required": False, "desc": "Fraction of parallel component remaining after reweighting (default 0.68)"},
    "sampling_label": {"type": "str", "required": False, "desc": "Legend label for lower stacked bar"},
    "residual_label": {"type": "str", "required": False, "desc": "Legend label for upper stacked bar"},
    "unattainable_label": {"type": "str", "required": False, "desc": "Annotation inside shaded lower-bound region"},
    "xlabel": {"type": "str", "required": False, "desc": "Shared x-axis label"},
    "titles": {"type": "list[str]", "required": False, "shape": (2,), "desc": "Two panel titles [(a), (b)]"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T16."""
    return {
        "rate": [0.5, 1.0, 2.0, 4.0],
        "sampling": [1.8, 2.6, 3.3, 3.8],
        "residual": [0.9, 2.4, 5.5, 11.2],
        "parallel": [2.6, 4.5, 6.4, 8.6],
        "normal": [5.5, 8.1, 12.5, 18.4],
        "reweight_factor": 0.68,
        "sampling_label": "Sampling error",
        "residual_label": "Residual error",
        "unattainable_label": "Unattainable by reweighting",
        "xlabel": "Learning rate (multiple of baseline)",
        "titles": ["(a) Loss gap by source", "(b) Distance after reweighting"],
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 5:
        raise ValueError(f"T16 CSV requires rate, sampling, residual, parallel, and normal columns, got {names}")
    r_key = next((k for k in ("rate", "lr", "x") if k in cols), names[0])
    s_key = next((k for k in ("sampling", "sampling_error", "comp1") if k in cols), names[1])
    res_key = next((k for k in ("residual", "residual_error", "comp2") if k in cols), names[2])
    p_key = next((k for k in ("parallel", "in_span") if k in cols), names[3])
    n_key = next((k for k in ("normal", "orthogonal", "ortho") if k in cols), names[4])
    return {
        "rate": [float(v) for v in cols[r_key]],
        "sampling": [float(v) for v in cols[s_key]],
        "residual": [float(v) for v in cols[res_key]],
        "parallel": [float(v) for v in cols[p_key]],
        "normal": [float(v) for v in cols[n_key]],
    }


def _normalize(d: dict) -> dict:
    rate = np.asarray(d.get("rate", []), dtype=float)
    sampling = np.asarray(d.get("sampling", []), dtype=float)
    residual = np.asarray(d.get("residual", []), dtype=float)
    parallel = np.asarray(d.get("parallel", []), dtype=float)
    normal = np.asarray(d.get("normal", []), dtype=float)
    if rate.ndim != 1 or rate.size < 2:
        raise ValueError("rate must be a 1D list with >= 2 positive values")
    if not all(arr.shape == rate.shape for arr in (sampling, residual, parallel, normal)):
        raise ValueError("rate, sampling, residual, parallel, and normal must have equal lengths")
    if not all(np.isfinite(arr).all() for arr in (rate, sampling, residual, parallel, normal)):
        raise ValueError("All numeric arrays must be finite")
    if np.any(rate <= 0):
        raise ValueError("rate values must be strictly positive")
    total = sampling + residual
    if np.any(sampling < 0) or np.any(residual < 0) or np.any(total == 0):
        raise ValueError("For signed terms use a diverging chart (sampling and residual must be >= 0 with positive total)")
    if np.any(np.hypot(parallel, normal) <= 0):
        raise ValueError("parallel and normal cannot both be zero")
    rf = float(d.get("reweight_factor", 0.68))
    if not (0.0 <= rf <= 1.0):
        raise ValueError("reweight_factor must lie in [0, 1]")
    if d.get("titles") is not None and len(d["titles"]) != 2:
        raise ValueError("titles must contain exactly 2 strings")
    d["rate"] = rate.tolist()
    d["sampling"] = sampling.tolist()
    d["residual"] = residual.tolist()
    d["parallel"] = parallel.tolist()
    d["normal"] = normal.tolist()
    d["reweight_factor"] = rf
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T16 data."""
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Stacked loss-gap decomposition alongside an independent orthogonal distance bound."""
    d = adapt_data(data)
    rate = np.asarray(d["rate"], dtype=float)
    sampling = np.asarray(d["sampling"], dtype=float)
    residual = np.asarray(d["residual"], dtype=float)
    total = sampling + residual
    parallel = np.asarray(d["parallel"], dtype=float)
    normal = np.asarray(d["normal"], dtype=float)
    rf = float(d["reweight_factor"])
    titles = d.get("titles") or ["(a) Loss gap by source", "(b) Distance after reweighting"]
    xlabel = d.get("xlabel", "Learning rate (multiple of baseline)")

    # In modern style where style.ORANGE == style.RED, use style.GOLD so stacked segments stay distinct.
    sampling_col = style.GOLD if style.THEME.get("style") == "modern" else style.ORANGE

    fig, axes = plt.subplots(1, 2, figsize=style.figsize(2.55), gridspec_kw=dict(wspace=0.33))
    a, b = axes
    pos = np.arange(len(rate))
    a.bar(pos, sampling, width=0.57, color=sampling_col, label=d.get("sampling_label", "Sampling error"))
    a.bar(pos, residual, bottom=sampling, width=0.57, color=style.RED, label=d.get("residual_label", "Residual error"))
    a.grid(visible=False, axis="x")
    a.tick_params(axis="x", length=0)
    y_a_hi = 19.0 if float(total.max()) <= 16.0 else float(total.max()) * 1.28
    a.set(title=titles[0], ylabel="Loss gap (millinats)", ylim=(0.0, y_a_hi), xlabel=xlabel)
    a.set_xticks(pos)
    a.set_xticklabels([f"{r:g}" for r in rate])
    a.legend(loc="upper left", fontsize=7.0)
    style.label_values(a, pos, total, fmt="{:.1f}", dy=0.026 * y_a_hi, color=style.INK)

    base = np.hypot(parallel, normal)
    bound = 100.0 * normal / base
    candidate = 100.0 * np.hypot(rf * parallel, normal) / base
    y_b_lo = 65.0 if float(bound.min()) >= 75.0 else max(0.0, float(bound.min()) - 18.0)
    b.axhline(100.0, color=style.BLUE, ls=style.DASH_S, lw=1.2, label="Baseline")
    b.plot(rate, candidate, color=style.RED, marker="^", ms=5.6, mec="white", mew=0.8, label="Reweighted")
    b.plot(rate, bound, color=style.INK, marker="s", ms=4.8, mec="white", mew=0.8, label="Lower bound")
    b.fill_between(rate, y_b_lo, bound, color=style.REDS[0], alpha=0.20, lw=0)
    b.set_xscale("log", base=2)
    b.set_xticks(rate)
    b.set_xticklabels([f"{r:g}" for r in rate])
    x_lo = 0.35 if (rate.min() == 0.5 and rate.max() == 4.0) else float(rate.min()) * 0.70
    x_hi = 5.65 if (rate.min() == 0.5 and rate.max() == 4.0) else float(rate.max()) * 1.41
    b.set(title=titles[1], xlabel=xlabel, ylabel="Distance (% of baseline)", xlim=(x_lo, x_hi), ylim=(y_b_lo, 103.0))
    if d.get("unattainable_label"):
        ux = 1.45 if (rate.min() == 0.5 and rate.max() == 4.0) else float(np.sqrt(rate.min() * rate.max()))
        uy = 81.0 if y_b_lo == 65.0 else (y_b_lo + 0.42 * (float(bound.min()) - y_b_lo))
        b.text(ux, uy, d["unattainable_label"], ha="center", fontsize=7.5, color=style.REDS[2])
    b.legend(loc="lower left", fontsize=6.7)

    style.align_xlabels(fig, axes)
    stats = {
        "total_millinats": [style.r_half(float(v), 2) for v in total],
        "bound_pct": [style.r_half(float(v), 2) for v in bound],
        "candidate_pct": [style.r_half(float(v), 2) for v in candidate],
        "row_misalignment_pt": style.r_half(style.check_row(fig, axes), 2),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
