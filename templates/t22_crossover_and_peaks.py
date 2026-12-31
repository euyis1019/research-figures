"""T22 · Factorial crossover and the best sampled setting for each method.
Panel (a) separates early vs. late hyperparameter effects via a 2x2 crossover; panel (b)
plots unsmoothed sweeps with stars marking observed maxima (including ties)."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import io


DATA_SCHEMA = {
    "crossover_xlabels": {"type": "list[str]", "required": True, "shape": (2,), "desc": "Two late-setting x-tick labels in panel (a)"},
    "crossover_series": {
        "type": "list[dict]",
        "required": True,
        "desc": "Panel (a) factorial series [{label, scores: [v0, v1], dy?: [dy0, dy1]}]",
    },
    "rates": {"type": "list[float]", "required": True, "desc": "Positive log2 sweep x-values in panel (b)"},
    "methods": {
        "type": "list[dict]",
        "required": True,
        "desc": "Panel (b) sweep methods [{label, values: [...]}]",
    },
    "xlabel_left": {"type": "str", "required": False, "desc": "Panel (a) x-axis label"},
    "ylabel_left": {"type": "str", "required": False, "desc": "Panel (a) y-axis label"},
    "xlabel_right": {"type": "str", "required": False, "desc": "Panel (b) x-axis label"},
    "ylabel_right": {"type": "str", "required": False, "desc": "Panel (b) y-axis label"},
    "titles": {"type": "list[str]", "required": False, "shape": (2,), "desc": "Two panel titles [(a), (b)]"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T22."""
    return {
        "crossover_xlabels": ["Low", "High"],
        "crossover_series": [
            {"label": "Low early rate", "scores": [4.2, 14.5], "dy": [-1.0, 0.6]},
            {"label": "High early rate", "scores": [5.6, 12.8], "dy": [0.6, -0.9]},
        ],
        "rates": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0],
        "methods": [
            {"label": "Endpoint", "values": [72.0, 74.0, 73.0, 70.0, 66.0, 60.0]},
            {"label": "Average", "values": [70.0, 72.0, 76.0, 75.0, 72.0, 68.0]},
            {"label": "Decay", "values": [68.0, 70.0, 74.0, 77.0, 79.0, 75.0]},
        ],
        "xlabel_left": "Late learning rate",
        "ylabel_left": "Loss gap (millinats)",
        "xlabel_right": "Learning rate (multiple of baseline)",
        "ylabel_right": "Score (%)",
        "titles": ["(a) Switch the rate halfway through", "(b) Best observed rate by method"],
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 2:
        raise ValueError(f"T22 CSV requires a rate column plus >= 1 method column, got {names}")
    r_key = next((k for k in ("rate", "rates", "lr", "x") if k in cols), names[0])
    rates = [float(v) for v in cols[r_key]]
    methods = [{"label": col, "values": [float(v) for v in cols[col]]} for col in names if col != r_key]
    return {"rates": rates, "methods": methods}


def _normalize(d: dict) -> dict:
    xl = d.get("crossover_xlabels", [])
    if len(xl) != 2:
        raise ValueError("crossover_xlabels must have length 2")
    d["crossover_xlabels"] = [str(v) for v in xl]

    cs = d.get("crossover_series")
    if not isinstance(cs, list) or len(cs) < 1:
        raise ValueError("crossover_series must be a non-empty list")
    clean_cs = []
    for idx, item in enumerate(cs):
        if not isinstance(item, dict) or "scores" not in item:
            raise ValueError(f"crossover_series[{idx}] must be a dict with 'scores'")
        sc = np.asarray(item["scores"], dtype=float)
        if sc.shape != (2,) or not np.isfinite(sc).all():
            raise ValueError(f"crossover_series[{idx}]['scores'] must have 2 finite values")
        entry = {"label": str(item.get("label", f"Series {idx + 1}")), "scores": sc.tolist()}
        if item.get("dy") is not None:
            dy = np.asarray(item["dy"], dtype=float)
            if dy.shape != (2,) or not np.isfinite(dy).all():
                raise ValueError(f"crossover_series[{idx}]['dy'] must have 2 finite offsets")
            entry["dy"] = dy.tolist()
        clean_cs.append(entry)
    d["crossover_series"] = clean_cs

    rates = np.asarray(d.get("rates", []), dtype=float)
    if rates.ndim != 1 or rates.size < 2 or not np.isfinite(rates).all() or np.any(rates <= 0):
        raise ValueError("rates must be a finite positive 1D list with >= 2 points")
    methods = d.get("methods")
    if not isinstance(methods, list) or len(methods) < 1:
        raise ValueError("methods must be a non-empty list")
    clean_m = []
    for idx, item in enumerate(methods):
        if not isinstance(item, dict) or "values" not in item:
            raise ValueError(f"methods[{idx}] must be a dict with 'values'")
        vals = np.asarray(item["values"], dtype=float)
        if vals.shape != rates.shape or not np.isfinite(vals).all():
            raise ValueError(f"methods[{idx}]['values'] must match rates length ({rates.size})")
        clean_m.append({"label": str(item.get("label", f"Method {idx + 1}")), "values": vals.tolist()})
    if d.get("titles") is not None and len(d["titles"]) != 2:
        raise ValueError("titles must contain exactly 2 strings")
    d["rates"] = rates.tolist()
    d["methods"] = clean_m
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T22 data."""
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Factorial crossover paired with unsmoothed hyperparameter sweeps and peak stars."""
    d = adapt_data(data)
    titles = d.get("titles") or ["(a) Switch the rate halfway through", "(b) Best observed rate by method"]

    fig, axes = plt.subplots(1, 2, figsize=style.figsize(2.55), gridspec_kw=dict(wspace=0.32))
    a, b = axes
    stats = {}

    c_styles = [
        (style.BLUES, "o", "-", [-1.0, 0.6]),
        (style.REDS, "D", style.DASH, [0.6, -0.9]),
        ([style.PALE_TEAL, style.TEAL, style.TEAL_DEEP], "s", style.DOT, [0.7, 0.7]),
    ]
    all_a = []
    for idx, item in enumerate(d["crossover_series"]):
        fam, mk, ls, def_dy = c_styles[idx % len(c_styles)]
        scores = item["scores"]
        dy = item.get("dy", def_dy)
        a.plot([0, 1], scores, label=item["label"], color=fam[1], marker=mk, ls=ls,
               ms=5.3, mec="white", mew=0.9)
        style.label_values(a, [0, 1], scores, fmt="{:.1f}", dy=dy, color=fam[2])
        stats[item["label"]] = [style.r_half(float(v), 2) for v in scores]
        all_a.extend(scores)

    a.set_xticks([0, 1])
    a.set_xticklabels(d["crossover_xlabels"])
    a_lo = 0.0 if min(all_a) >= 2.0 else min(all_a) - 3.0
    a_hi = 19.0 if (min(all_a) >= 2.0 and max(all_a) <= 16.0) else max(all_a) * 1.28
    a.set(
        xlim=(-0.15, 1.15), ylim=(a_lo, a_hi),
        xlabel=d.get("xlabel_left", "Late learning rate"),
        ylabel=d.get("ylabel_left", "Loss gap (millinats)"),
        title=titles[0],
    )
    a.legend(loc="upper left", fontsize=7.0)

    rates = np.asarray(d["rates"], dtype=float)
    m_styles = [
        (style.GRAY, "o", style.DOT),
        (style.BLUE, "D", "-"),
        (style.RED, "s", style.DASH),
        (style.TEAL, "^", style.DASH_S),
        (style.PURPLE, "v", "-"),
    ]
    all_b = []
    for idx, item in enumerate(d["methods"]):
        col, mk, ls = m_styles[idx % len(m_styles)]
        values = np.asarray(item["values"], dtype=float)
        best = values == values.max()
        b.plot(rates, values, marker=mk, ls=ls, color=col, mec="white", mew=0.8, label=item["label"])
        b.plot(rates[best], values[best], ls="none", marker="*", ms=11.0, color=col,
               mec=style.INK, mew=0.65, zorder=5)
        stats[item["label"] + "_best_rate"] = [float(v) for v in rates[best]]
        all_b.extend(values.tolist())

    b.set_xscale("log", base=2)
    b.set_xticks(rates)
    b.set_xticklabels([f"{r:g}" for r in rates])
    is_canon_b = (rates.min() == 0.25 and rates.max() == 8.0 and min(all_b) >= 59.0 and max(all_b) <= 80.0)
    b_xlo = 0.20 if is_canon_b else float(rates.min()) * 0.80
    b_xhi = 10.0 if is_canon_b else float(rates.max()) * 1.25
    b_ylo = 57.0 if is_canon_b else min(all_b) - 0.22 * max(max(all_b) - min(all_b), 4.0)
    b_yhi = 82.0 if is_canon_b else max(all_b) + 0.16 * max(max(all_b) - min(all_b), 4.0)
    b.set(
        xlim=(b_xlo, b_xhi), ylim=(b_ylo, b_yhi),
        xlabel=d.get("xlabel_right", "Learning rate (multiple of baseline)"),
        ylabel=d.get("ylabel_right", "Score (%)"),
        title=titles[1],
    )
    b.legend(loc="lower left", fontsize=6.8)

    style.align_xlabels(fig, axes)
    stats["row_misalignment_pt"] = style.r_half(style.check_row(fig, axes), 2)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
