"""T32 · Atomic subgroup effect-size forest plot with isolated reference.
Single-concept template wrapping figkit.charts.forest_plot(): horizontal 95% confidence
intervals, dashed null line, subtle alternating group bands, direct signed readouts, and
hollow/dashed isolated reference row (`ref_idx`)."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "subgroups": {"type": "list[str]", "required": True, "desc": "Row labels (subgroups or studies)"},
    "est": {"type": "list[float]", "required": True, "desc": "Point estimates for each subgroup"},
    "ci_lo": {"type": "list[float]", "required": False, "desc": "Lower 95% CI bounds (or supply half_ci)"},
    "ci_hi": {"type": "list[float]", "required": False, "desc": "Upper 95% CI bounds (or supply half_ci)"},
    "half_ci": {"type": "list[float]", "required": False, "desc": "Optional symmetric CI half-widths when ci_lo/ci_hi omitted"},
    "ref": {"type": "float", "required": False, "desc": "Vertical null/reference line x-value (default 0.0)"},
    "ref_idx": {"type": "int", "required": False, "desc": "Optional row index rendered as isolated hollow/dashed reference"},
    "group_bands": {"type": "list", "required": False, "non_empty": False, "desc": "Optional list of [start_row, end_row] shaded bands"},
    "colors": {"type": "list[str]", "required": False, "desc": "Optional custom hex/color list matching subgroups"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
    "xlim": {"type": "list[float]", "required": False, "desc": "Optional [xmin, xmax] override"},
    "xticks": {"type": "list[float]", "required": False, "desc": "Optional explicit x-tick positions"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T32."""
    est = [8.3, 6.1, 9.8, 7.4, 8.9, 5.2, 6.8]
    half_ci = [1.2, 1.8, 1.5, 1.6, 1.4, 2.1, 1.7]
    return {
        "subgroups": [
            "Overall",
            "Short ctx",
            "Long ctx",
            "Low-res",
            "High-res",
            "OOD shift",
            "Ref-V4†",
        ],
        "est": est,
        "ci_lo": [round(e - h, 4) for e, h in zip(est, half_ci)],
        "ci_hi": [round(e + h, 4) for e, h in zip(est, half_ci)],
        "half_ci": None,
        "ref": 0.0,
        "ref_idx": 6,
        "group_bands": [[1, 2], [5, 5]],
        "colors": None,
        "xlabel": r"gain $\Delta$ acc. (pp, 95% CI)",
        "title": "Subgroup effect sizes with 95% confidence intervals",
        "xlim": None,
        "xticks": None,
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 3:
        raise ValueError(f"T32 CSV requires label, est, and CI columns, got {names}")
    l_key = next((k for k in ("subgroup", "subgroups", "label", "name") if k in cols), names[0])
    e_key = next((k for k in ("est", "estimate", "mean", "effect", "gain") if k in cols), names[1])
    lo_key = next((k for k in ("ci_lo", "lo", "low", "lower") if k in cols), None)
    hi_key = next((k for k in ("ci_hi", "hi", "high", "upper") if k in cols), None)
    hc_key = next((k for k in ("half_ci", "ci", "err", "se") if k in cols), None)
    out = {
        "subgroups": [str(v) for v in cols[l_key]],
        "est": [float(v) for v in cols[e_key]],
        "ref_idx": None,
        "group_bands": [],
        "colors": None,
        "xlim": None,
        "xticks": None,
    }
    if lo_key is not None and hi_key is not None:
        out["ci_lo"] = [float(v) for v in cols[lo_key]]
        out["ci_hi"] = [float(v) for v in cols[hi_key]]
        out["half_ci"] = None
    elif hc_key is not None:
        out["half_ci"] = [float(v) for v in cols[hc_key]]
        out["ci_lo"] = None
        out["ci_hi"] = None
    elif len(names) >= 4:
        out["ci_lo"] = [float(v) for v in cols[names[2]]]
        out["ci_hi"] = [float(v) for v in cols[names[3]]]
        out["half_ci"] = None
    else:
        out["half_ci"] = [float(v) for v in cols[names[2]]]
        out["ci_lo"] = None
        out["ci_hi"] = None
    return out


def _normalize(d: dict) -> dict:
    subgroups = [str(v) for v in d.get("subgroups", [])]
    n = len(subgroups)
    if n < 1:
        raise ValueError("subgroups must be non-empty")
    est = np.asarray(d.get("est", []), dtype=float)
    if est.shape != (n,) or not np.all(np.isfinite(est)):
        raise ValueError(f"est ({est.shape}) must be finite and match subgroups length ({n})")

    if d.get("ci_lo") is None and d.get("ci_hi") is None and d.get("half_ci") is not None:
        hc = np.asarray(d["half_ci"], dtype=float)
        if hc.shape != (n,) or not np.all(np.isfinite(hc)) or np.any(hc < 0):
            raise ValueError(f"half_ci must have length {n} with finite non-negative values")
        lo = est - hc
        hi = est + hc
    else:
        if d.get("ci_lo") is None or d.get("ci_hi") is None:
            raise ValueError("Provide both ci_lo and ci_hi, or provide half_ci")
        lo = np.asarray(d["ci_lo"], dtype=float)
        hi = np.asarray(d["ci_hi"], dtype=float)
        if lo.shape != (n,) or hi.shape != (n,):
            raise ValueError(f"ci_lo ({lo.shape}) and ci_hi ({hi.shape}) must match subgroups ({n})")
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError("ci_lo and ci_hi must contain finite numbers")
        if np.any(lo > hi):
            raise ValueError("ci_lo must not exceed ci_hi")

    if d.get("ref_idx") is not None:
        ri = int(d["ref_idx"])
        if not (0 <= ri < n):
            raise ValueError(f"ref_idx {ri} out of bounds for {n} subgroups")
        d["ref_idx"] = ri
    if d.get("colors") is not None and len(d["colors"]) != n:
        raise ValueError(f"colors length ({len(d['colors'])}) must match subgroups ({n})")

    d["subgroups"] = subgroups
    d["est"] = [float(v) for v in est]
    d["ci_lo"] = [float(v) for v in lo]
    d["ci_hi"] = [float(v) for v in hi]
    d["ref"] = float(d.get("ref", 0.0))
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T32 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "half_ci" in raw and "ci_lo" not in raw and "ci_hi" not in raw:
            raw["ci_lo"] = None
            raw["ci_hi"] = None
        if "subgroups" in raw and len(raw["subgroups"]) != len(default_data()["subgroups"]):
            raw.setdefault("ref_idx", None)
            raw.setdefault("group_bands", [])
            raw.setdefault("colors", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Subgroup effect-size forest plot with 95% CIs and isolated reference."""
    d = adapt_data(data)
    subgroups = d["subgroups"]
    est = np.asarray(d["est"], dtype=float)
    ci_lo = np.asarray(d["ci_lo"], dtype=float)
    ci_hi = np.asarray(d["ci_hi"], dtype=float)
    ref = float(d["ref"])
    ref_idx = d.get("ref_idx")

    if d.get("colors") is not None:
        cols = list(d["colors"])
    elif len(subgroups) == 7 and ref_idx == 6:
        cols = [
            style.BLUES[2], style.BLUE, style.BLUE,
            style.BLUE, style.BLUE, style.REDS[1], style.NAVY,
        ]
    else:
        cols = [
            style.BLUES[2] if i == 0 else (
                style.NAVY if (ref_idx is not None and i == ref_idx) else (
                    style.BLUE if e >= ref else style.REDS[1]
                )
            )
            for i, e in enumerate(est)
        ]

    bands = [tuple(b) for b in (d.get("group_bands") or [])]

    fig, ax = plt.subplots(figsize=style.figsize(2.85))
    fig.subplots_adjust(left=0.17, right=0.96, bottom=0.19, top=0.87)

    charts.forest_plot(
        ax, subgroups, est, ci_lo, ci_hi,
        colors=cols, ref=ref, ref_idx=ref_idx,
        group_bands=bands or None,
        ms=4.8, lw=1.45,
    )

    xmin_v = float(min(ci_lo.min(), ref))
    xmax_v = float(max(ci_hi.max(), ref))
    is_canon = (xmin_v >= -0.5 and xmax_v <= 11.6 and ref == 0.0 and d.get("xlim") is None)
    if d.get("xlim") is not None:
        x0, x1 = float(d["xlim"][0]), float(d["xlim"][1])
    elif is_canon:
        x0, x1 = -1.4, 13.8
    else:
        span = max(xmax_v - xmin_v, 1.0)
        x0, x1 = xmin_v - 0.14 * span, xmax_v + 0.28 * span

    pad = 0.35 if is_canon else 0.025 * (x1 - x0)
    for idx, (e, hi) in enumerate(zip(est, ci_hi)):
        ax.text(
            float(hi) + pad, idx, style.fmt_num(float(e), 1, sign=True),
            va="center", ha="left", fontsize=7.0, color=style.INK2,
        )

    ax.set_xlim(x0, x1)
    if d.get("xticks") is not None:
        ax.set_xticks(d["xticks"])
    elif is_canon:
        ax.set_xticks([0, 4, 8, 12])

    ax.set_xlabel(d.get("xlabel", r"gain $\Delta$ acc. (pp, 95% CI)"))
    ax.set_title(d.get("title", "Subgroup effect sizes with 95% confidence intervals"))

    stats = {"overall_gain_pp": style.r_half(float(est[0]), 2)}
    if len(est) >= 6:
        stats["ood_gain_pp"] = style.r_half(float(est[5]), 2)
    if ref_idx is not None:
        stats["ref_gain_pp"] = style.r_half(float(est[ref_idx]), 2)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
