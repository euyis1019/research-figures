"""T14 · Opposing trends from the same synthetic sweep, with explicit denominators.
Two-panel comparison derived from the same three endpoints (reference, endpoint, average):
panel (a) shows absolute gain (millinats) while panel (b) shows recovered share of the
available reference improvement (%)."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import io


DATA_SCHEMA = {
    "rate": {"type": "list[float]", "required": True, "desc": "Positive sweep x values (e.g., learning-rate multiples)"},
    "reference": {"type": "list[float]", "required": True, "desc": "Reference (target) loss at each rate (lower is better)"},
    "endpoint": {"type": "list[float]", "required": True, "desc": "Baseline endpoint loss at each rate (> reference)"},
    "average": {"type": "list[float]", "required": True, "desc": "Method/average loss at each rate"},
    "xlabel": {"type": "str", "required": False, "desc": "Shared x-axis label"},
    "ylabel_gain": {"type": "str", "required": False, "desc": "Panel (a) y-axis label"},
    "ylabel_share": {"type": "str", "required": False, "desc": "Panel (b) y-axis label"},
    "titles": {"type": "list[str]", "required": False, "shape": (2,), "desc": "Two panel titles [(a), (b)]"},
    "gap_note": {"type": "str", "required": False, "desc": "Annotation inside unrecovered-share shading"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T14."""
    rate = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    reference = np.array([2.16, 2.12, 2.09, 2.08, 2.11])
    endpoint = reference + 0.017 * rate**0.7 + 0.003 * rate**1.6
    average = reference + 0.003 * rate**1.6
    return {
        "rate": io.json_ready(rate),
        "reference": io.json_ready(np.round(reference, 6)),
        "endpoint": io.json_ready(np.round(endpoint, 6)),
        "average": io.json_ready(np.round(average, 6)),
        "xlabel": "Learning rate (multiple of baseline)",
        "ylabel_gain": "Loss reduction (millinats)",
        "ylabel_share": "Reference gain recovered (%)",
        "titles": ["(a) Larger absolute gain", "(b) Smaller share of the reference gain"],
        "gap_note": "Unrecovered share",
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 4:
        raise ValueError(f"T14 CSV requires rate, reference, endpoint, and average columns, got {names}")
    r_key = next((k for k in ("rate", "lr", "x") if k in cols), names[0])
    ref_key = next((k for k in ("reference", "ref", "decay") if k in cols), names[1])
    end_key = next((k for k in ("endpoint", "base", "baseline") if k in cols), names[2])
    avg_key = next((k for k in ("average", "avg", "method", "ours") if k in cols), names[3])
    return {
        "rate": [float(v) for v in cols[r_key]],
        "reference": [float(v) for v in cols[ref_key]],
        "endpoint": [float(v) for v in cols[end_key]],
        "average": [float(v) for v in cols[avg_key]],
    }


def _normalize(d: dict) -> dict:
    rate = np.asarray(d.get("rate", []), dtype=float)
    ref = np.asarray(d.get("reference", []), dtype=float)
    end = np.asarray(d.get("endpoint", []), dtype=float)
    avg = np.asarray(d.get("average", []), dtype=float)
    if rate.ndim != 1 or rate.size < 2:
        raise ValueError("rate must be a 1D sequence with >= 2 positive values")
    if not (ref.shape == end.shape == avg.shape == rate.shape):
        raise ValueError("rate, reference, endpoint, and average must have matching lengths")
    if not all(np.isfinite(arr).all() for arr in (rate, ref, end, avg)):
        raise ValueError("rate, reference, endpoint, and average must contain finite numbers")
    if np.any(rate <= 0):
        raise ValueError("rate values must be strictly positive for log2 axis")
    if np.any((end - ref) <= 0):
        raise ValueError("A recovery percentage needs a positive reference improvement (endpoint > reference)")
    if d.get("titles") is not None and len(d["titles"]) != 2:
        raise ValueError("titles must contain exactly 2 strings")
    d["rate"] = rate.tolist()
    d["reference"] = ref.tolist()
    d["endpoint"] = end.tolist()
    d["average"] = avg.tolist()
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T14 data."""
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Opposing absolute-gain and recovered-share trends computed from common endpoints."""
    d = adapt_data(data)
    rate = np.asarray(d["rate"], dtype=float)
    reference = np.asarray(d["reference"], dtype=float)
    endpoint = np.asarray(d["endpoint"], dtype=float)
    average = np.asarray(d["average"], dtype=float)
    gain = endpoint - average
    available = endpoint - reference
    share = gain / available * 100.0
    titles = d.get("titles") or ["(a) Larger absolute gain", "(b) Smaller share of the reference gain"]

    fig, axes = plt.subplots(1, 2, figsize=style.figsize(2.45), gridspec_kw=dict(wspace=0.30))
    x_lo = 0.20 if (rate.min() == 0.25 and rate.max() == 4.0) else float(rate.min()) * 0.80
    x_hi = 4.95 if (rate.min() == 0.25 and rate.max() == 4.0) else float(rate.max()) * 1.24
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(rate)
        ax.set_xticklabels([f"{r:g}" for r in rate])
        ax.set(xlim=(x_lo, x_hi), xlabel=d.get("xlabel", "Learning rate (multiple of baseline)"))
        ax.minorticks_off()

    a, b = axes
    gain_mn = gain * 1000.0
    a.plot(rate, gain_mn, color=style.BLUE, marker="o", ms=5.4, mec="white", mew=0.9)
    a.fill_between(rate, 0, gain_mn, color=style.BLUES[0], alpha=0.25, lw=0)
    y_a_hi = 55.0 if float(gain_mn.max()) <= 48.0 and float(gain_mn.min()) >= 0.0 else float(gain_mn.max()) * 1.25
    y_a_lo = 0.0 if float(gain_mn.min()) >= 0.0 else float(gain_mn.min()) * 1.15
    a.set(title=titles[0], ylabel=d.get("ylabel_gain", "Loss reduction (millinats)"), ylim=(y_a_lo, y_a_hi))

    b.axhline(100.0, color=style.INK2, ls=style.DASH_S, lw=0.9)
    b.plot(rate, share, color=style.RED, marker="D", ms=5.0, mec="white", mew=0.9)
    b.fill_between(rate, share, 100.0, color=style.REDS[0], alpha=0.24, lw=0)
    y_b_lo = 52.0 if float(share.min()) >= 58.0 else max(0.0, float(share.min()) - 14.0)
    y_b_hi = 103.0 if float(share.max()) <= 100.5 else float(share.max()) + 6.0
    if d.get("gap_note"):
        note_x = 1.28 if (rate.min() == 0.25 and rate.max() == 4.0) else float(np.sqrt(rate.min() * rate.max()))
        b.text(note_x, min(94.0, y_b_hi - 8.5), d["gap_note"], fontsize=7.4, color=style.REDS[2])
    b.set(title=titles[1], ylabel=d.get("ylabel_share", "Reference gain recovered (%)"), ylim=(y_b_lo, y_b_hi))

    for i, align in [(0, "left"), (-1, "right")]:
        a.annotate(f"{gain_mn[i]:.1f}", (rate[i], gain_mn[i]), xytext=(0, 7),
                   textcoords="offset points", ha=align, color=style.BLUES[2], fontsize=7.5)
        b.annotate(f"{share[i]:.1f}%", (rate[i], share[i]), xytext=(0, -12),
                   textcoords="offset points", ha=align, color=style.REDS[2], fontsize=7.5)

    style.align_xlabels(fig, axes)
    stats = {
        "gain_millinats": [style.r_half(float(v), 2) for v in gain_mn],
        "share_pct": [style.r_half(float(v), 2) for v in share],
        "row_misalignment_pt": style.r_half(style.check_row(fig, axes), 2),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
