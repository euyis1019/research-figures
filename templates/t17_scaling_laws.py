"""T17 · Several synthetic groups on a common axis and log-log fits for group A.
Panel (a) compares unrecovered share across groups on a linear effective-step axis; panel (b)
fits independent power laws to gain and residual components within the selected group."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import io


DATA_SCHEMA = {
    "groups": {
        "type": "list[dict]",
        "required": True,
        "desc": "Group dicts with label, x (positive effective step), gain (positive), gap (positive)",
    },
    "fit_group_idx": {"type": "int", "required": False, "desc": "Index of group fitted on log-log panel (b) (default 0)"},
    "xlabel_left": {"type": "str", "required": False, "desc": "Panel (a) x-axis label"},
    "ylabel_left": {"type": "str", "required": False, "desc": "Panel (a) y-axis label"},
    "xlabel_right": {"type": "str", "required": False, "desc": "Panel (b) x-axis label"},
    "ylabel_right": {"type": "str", "required": False, "desc": "Panel (b) y-axis label"},
    "titles": {"type": "list[str]", "required": False, "shape": (2,), "desc": "Two panel titles [(a), (b)]"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T17."""
    return {
        "groups": [
            {
                "label": "Group A",
                "x": [1.0, 2.0, 4.0, 8.0, 16.0],
                "gain": [14.0, 23.0, 32.0, 52.0, 75.0],
                "gap": [0.3, 1.0, 4.3, 13.0, 48.0],
            },
            {
                "label": "Group B",
                "x": [1.4, 3.0, 6.0, 12.0],
                "gain": [17.0, 30.0, 42.0, 66.0],
                "gap": [0.6, 2.1, 8.9, 32.0],
            },
            {
                "label": "Group C",
                "x": [2.5, 5.0, 10.0, 14.0],
                "gain": [28.0, 35.0, 56.0, 70.0],
                "gap": [1.7, 6.1, 20.0, 35.0],
            },
        ],
        "fit_group_idx": 0,
        "xlabel_left": "Effective step size",
        "ylabel_left": "Unrecovered share (%)",
        "xlabel_right": r"Effective step size $x$",
        "ylabel_right": "Loss component (millinats)",
        "titles": ["(a) Groups on a common scale", "(b) Power-law fits within group A"],
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 4:
        raise ValueError(f"T17 CSV requires group, x, gain, and gap columns, got {names}")
    g_key = next((k for k in ("group", "label", "name") if k in cols), names[0])
    x_key = next((k for k in ("x", "step", "rate") if k in cols), names[1])
    gn_key = next((k for k in ("gain", "recovered") if k in cols), names[2])
    gp_key = next((k for k in ("gap", "residual") if k in cols), names[3])
    buckets: dict[str, dict] = {}
    for g, xv, gn, gp in zip(cols[g_key], cols[x_key], cols[gn_key], cols[gp_key]):
        gs = str(g)
        if gs not in buckets:
            buckets[gs] = {"label": gs, "x": [], "gain": [], "gap": []}
        buckets[gs]["x"].append(float(xv))
        buckets[gs]["gain"].append(float(gn))
        buckets[gs]["gap"].append(float(gp))
    return {"groups": list(buckets.values()), "fit_group_idx": 0}


def _normalize(d: dict) -> dict:
    groups = d.get("groups")
    if not isinstance(groups, list) or len(groups) == 0:
        raise ValueError("groups must be a non-empty list of group dicts")
    clean = []
    for idx, grp in enumerate(groups):
        if not isinstance(grp, dict):
            raise ValueError(f"groups[{idx}] must be a dict")
        x = np.asarray(grp.get("x", []), dtype=float)
        gain = np.asarray(grp.get("gain", []), dtype=float)
        gap = np.asarray(grp.get("gap", []), dtype=float)
        if x.ndim != 1 or x.size < 2 or gain.shape != x.shape or gap.shape != x.shape:
            raise ValueError(f"groups[{idx}] x, gain, gap must match with >= 2 points")
        if not all(np.isfinite(arr).all() for arr in (x, gain, gap)):
            raise ValueError(f"groups[{idx}] arrays must be finite")
        if not (np.all(x > 0) and np.all(gain > 0) and np.all(gap > 0)):
            raise ValueError(f"groups[{idx}] x, gain, and gap must be strictly positive for log-log fit")
        clean.append({
            "label": str(grp.get("label", f"Group {idx + 1}")),
            "x": x.tolist(),
            "gain": gain.tolist(),
            "gap": gap.tolist(),
        })
    fit_idx = int(d.get("fit_group_idx", 0))
    if not (0 <= fit_idx < len(clean)):
        raise ValueError(f"fit_group_idx {fit_idx} out of bounds for {len(clean)} groups")
    if d.get("titles") is not None and len(d["titles"]) != 2:
        raise ValueError("titles must contain exactly 2 strings")
    d["groups"] = clean
    d["fit_group_idx"] = fit_idx
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T17 data."""
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Multi-group sweep on a common axis paired with log-log power-law fits."""
    d = adapt_data(data)
    groups = d["groups"]
    fit_idx = int(d["fit_group_idx"])
    titles = d.get("titles") or ["(a) Groups on a common scale", "(b) Power-law fits within group A"]

    fig, axes = plt.subplots(1, 2, figsize=style.figsize(2.55), gridspec_kw=dict(wspace=0.36))
    a, b = axes
    stats = {}

    palette = [
        (style.BLUE, "o", "-"),
        (style.INK2, "^", style.DASH),
        (style.RED, "s", style.DOT),
        (style.TEAL, "D", style.DASH_S),
        (style.PURPLE, "v", "-"),
    ]
    all_x, all_share = [], []
    for idx, grp in enumerate(groups):
        x = np.asarray(grp["x"], dtype=float)
        gain = np.asarray(grp["gain"], dtype=float)
        gap = np.asarray(grp["gap"], dtype=float)
        share = 100.0 * gap / (gap + gain)
        col, mk, ls = palette[idx % len(palette)]
        a.plot(x, share, color=col, marker=mk, ls=ls, mec="white", mew=0.8,
               ms=5.0, lw=1.35, label=grp["label"])
        stats[grp["label"]] = [style.r_half(float(v), 2) for v in share]
        all_x.extend(x.tolist())
        all_share.extend(share.tolist())

    xmax = float(max(all_x))
    smax = float(max(all_share))
    is_canon_a = (xmax <= 16.5 and smax <= 41.0)
    a.set(
        xlim=(0.0, 17.0 if is_canon_a else xmax * 1.08),
        ylim=(0.0, 45.0 if is_canon_a else smax * 1.18),
        xlabel=d.get("xlabel_left", "Effective step size"),
        ylabel=d.get("ylabel_left", "Unrecovered share (%)"),
        title=titles[0],
    )
    if is_canon_a:
        a.set_xticks([0, 4, 8, 12, 16])
    a.legend(loc="upper left", fontsize=7.0)

    fg = groups[fit_idx]
    fx = np.asarray(fg["x"], dtype=float)
    fgain = np.asarray(fg["gain"], dtype=float)
    fgap = np.asarray(fg["gap"], dtype=float)
    is_canon_b = (len(fx) == 5 and fx[0] == 1.0 and fx[-1] == 16.0 and fgain.max() <= 80.0 and fgap.min() >= 0.25)

    for values, name, fam, marker, pos in [
        (fgain, "Gain", style.BLUES, "o", (1.05, 60.0) if is_canon_b else (float(fx[0]) * 1.05, float(fgain.max()) * 0.80)),
        (fgap, "Residual", style.REDS, "s", (3.4, 0.68) if is_canon_b else (float(np.sqrt(fx[0] * fx[-1])), float(fgap.min()) * 2.0)),
    ]:
        slope, intercept = np.polyfit(np.log(fx), np.log(values), 1)
        fit = np.exp(intercept) * fx**slope
        b.plot(fx, fit, color=fam[1], ls=style.DASH, lw=1.3)
        b.plot(fx, values, ls="none", color=fam[1], marker=marker, ms=5.6, mec="white", mew=0.9)
        b.text(*pos, rf"{name} $\propto x^{{{slope:.2f}}}$", color=fam[2], fontsize=7.7, bbox=style.bb())
        stats[name + "_exponent"] = round(float(slope), 4)

    b.set_xscale("log", base=2)
    b.set_yscale("log")
    b.set_xticks(fx)
    b.set_xticklabels([f"{v:g}" for v in fx])
    b.minorticks_off()
    b.set(
        xlim=(0.80, 20.0) if is_canon_b else (float(fx.min()) * 0.80, float(fx.max()) * 1.25),
        ylim=(0.18, 135.0) if is_canon_b else (min(float(fgain.min()), float(fgap.min())) * 0.55, max(float(fgain.max()), float(fgap.max())) * 1.80),
        xlabel=d.get("xlabel_right", r"Effective step size $x$"),
        ylabel=d.get("ylabel_right", "Loss component (millinats)"),
        title=titles[1],
    )

    style.align_xlabels(fig, axes)
    stats["row_misalignment_pt"] = style.r_half(style.check_row(fig, axes), 2)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
