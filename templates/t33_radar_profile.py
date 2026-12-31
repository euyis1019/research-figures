"""T33 · Atomic multi-benchmark polar radar profile.
Single-concept template wrapping figkit.charts.radar_axes() + radar_plot(): theme-tinted
polygonal grid with per-spoke independent bounds, non-overlapping quadrant-aware labels,
and hollow-diamond dashed isolated reference polygon (`is_ref=True`)."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "benchmarks": {"type": "list[str]", "required": True, "desc": "Spoke labels (>= 3 axes)"},
    "ranges": {
        "type": "list",
        "required": False,
        "desc": "Optional per-spoke [lo, hi] bounds matching benchmarks (auto-computed if omitted)",
    },
    "series": {
        "type": "list[dict]",
        "required": True,
        "desc": "Series dicts with label, values (matching benchmarks), and optional color, ls, fill_alpha, is_ref",
    },
    "rings": {"type": "int", "required": False, "desc": "Number of concentric polygonal rings (default 4)"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T33."""
    return {
        "benchmarks": ["MMLU", "GSM8K", "Math", "Code", "QA", "Robust"],
        "ranges": [[58.0, 74.0], [46.0, 66.0], [34.0, 54.0], [36.0, 52.0], [66.0, 80.0], [52.0, 72.0]],
        "series": [
            {"label": "SFT", "values": [64.2, 52.0, 38.4, 41.0, 71.5, 58.0], "fill_alpha": 0.08, "is_ref": False},
            {"label": "DPO", "values": [66.8, 56.4, 43.2, 44.5, 74.0, 62.1], "fill_alpha": 0.08, "is_ref": False},
            {"label": "Ref-V4†", "values": [68.0, 59.5, 46.8, 46.5, 75.4, 64.0], "fill_alpha": 0.0, "is_ref": True},
            {"label": "Ours", "values": [70.4, 63.1, 50.8, 49.2, 77.6, 69.5], "fill_alpha": 0.12, "is_ref": False},
        ],
        "rings": 4,
        "title": "Six-benchmark capability profile",
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 2:
        raise ValueError(f"T33 CSV requires benchmark column plus >= 1 method column, got {names}")
    b_key = next((k for k in ("benchmark", "benchmarks", "metric", "axis", "label") if k in cols), names[0])
    benchmarks = [str(v) for v in cols[b_key]]
    skip = {b_key}
    ranges = None
    if "lo" in cols and "hi" in cols:
        ranges = [[float(a), float(b)] for a, b in zip(cols["lo"], cols["hi"])]
        skip.update({"lo", "hi"})
    series = []
    for col in names:
        if col in skip:
            continue
        series.append({
            "label": col,
            "values": [float(v) for v in cols[col]],
            "is_ref": col.endswith("†") or col.lower().startswith("ref"),
        })
    if not series:
        raise ValueError(f"T33 CSV found no method columns in {names}")
    return {"benchmarks": benchmarks, "ranges": ranges, "series": series}


def _normalize(d: dict) -> dict:
    benchmarks = [str(v) for v in d.get("benchmarks", [])]
    n_axes = len(benchmarks)
    if n_axes < 3:
        raise ValueError(f"Radar chart requires at least 3 benchmarks, got {n_axes}")
    series = d.get("series")
    if not isinstance(series, list) or len(series) == 0:
        raise ValueError("series must be a non-empty list of series dicts")

    clean_series = []
    for idx, spec in enumerate(series):
        if not isinstance(spec, dict) or "values" not in spec:
            raise ValueError(f"series[{idx}] must be a dict containing 'values'")
        vals = np.asarray(spec["values"], dtype=float)
        if vals.shape != (n_axes,) or not np.all(np.isfinite(vals)):
            raise ValueError(f"series[{idx}]['values'] must have length {n_axes} with finite values")
        item = {
            "label": str(spec.get("label", f"Model {idx + 1}")),
            "values": [float(v) for v in vals],
            "is_ref": bool(spec.get("is_ref", False)),
        }
        if spec.get("color") is not None:
            item["color"] = str(spec["color"])
        if spec.get("ls") is not None:
            item["ls"] = spec["ls"]
        if spec.get("fill_alpha") is not None:
            item["fill_alpha"] = float(spec["fill_alpha"])
        clean_series.append(item)

    if d.get("ranges") is not None:
        raw_r = d["ranges"]
        if len(raw_r) != n_axes:
            raise ValueError(f"ranges length ({len(raw_r)}) must match benchmarks ({n_axes})")
        clean_r = []
        for j, pair in enumerate(raw_r):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"ranges[{j}] must be a [lo, hi] pair")
            lo, hi = float(pair[0]), float(pair[1])
            if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
                raise ValueError(f"ranges[{j}] must have finite lo < hi, got [{lo}, {hi}]")
            clean_r.append([lo, hi])
        d["ranges"] = clean_r

    d["benchmarks"] = benchmarks
    d["series"] = clean_series
    d["rings"] = int(d.get("rings", 4))
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T33 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "benchmarks" in raw and len(raw["benchmarks"]) != len(default_data()["benchmarks"]):
            raw.setdefault("ranges", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Multi-benchmark normalized polar radar profile with isolated reference."""
    d = adapt_data(data)
    benchmarks = d["benchmarks"]
    series = d["series"]

    if d.get("ranges") is not None:
        ranges = [tuple(r) for r in d["ranges"]]
    else:
        all_vals = np.vstack([s["values"] for s in series])
        lo_v = np.min(all_vals, axis=0)
        hi_v = np.max(all_vals, axis=0)
        span = np.where(hi_v > lo_v, hi_v - lo_v, 1.0)
        ranges = [(float(l - 0.15 * s), float(h + 0.12 * s)) for l, h, s in zip(lo_v, hi_v, span)]

    fig = plt.figure(figsize=(round(style.venue_width() * 0.66, 2), 3.10))
    ax = fig.add_subplot(111, projection="polar")
    fig.subplots_adjust(left=0.12, right=0.88, bottom=0.18, top=0.84)

    charts.radar_axes(
        ax, benchmarks, series=None, ranges=ranges,
        rings=d["rings"], r_lim=(0.20, 1.0), label_pad=1.18,
    )
    ang = ax._figkit_radar_angles

    default_cols = [style.REDS[1], style.GRAY, style.NAVY, style.BLUE, style.TEAL, style.PURPLE]
    default_ls = [style.DASH, style.DASH_S, "-", "-", style.DOT, style.DASH]

    for idx, spec in enumerate(series):
        is_ref = bool(spec.get("is_ref", False))
        col = spec.get("color") or (style.NAVY if is_ref else default_cols[idx % len(default_cols)])
        ls = spec.get("ls") if spec.get("ls") is not None else default_ls[idx % len(default_ls)]
        fa = spec.get("fill_alpha", 0.0 if is_ref else 0.10)
        z = 4.5 if is_ref else (5.0 if idx == len(series) - 1 else 3.0 + idx * 0.5)
        charts.radar_plot(
            ax, ang, spec["values"],
            color=col, ls=ls, label=spec["label"],
            fill_alpha=fa, is_ref=is_ref, zorder=z,
        )

    ax.set_title(d.get("title", "Six-benchmark capability profile"), pad=12)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.09),
        ncol=min(len(series), 4), fontsize=6.8, columnspacing=0.85, handlelength=1.4,
    )

    stats = {}
    by_label = {s["label"]: float(np.mean(s["values"])) for s in series}
    if "Ours" in by_label:
        stats["ours_mean"] = style.r_half(by_label["Ours"], 2)
    if "DPO" in by_label:
        stats["dpo_mean"] = style.r_half(by_label["DPO"], 2)
    if "Ref-V4†" in by_label:
        stats["ref_mean"] = style.r_half(by_label["Ref-V4†"], 2)
    if not stats:
        for s in series:
            stats[f"mean_{s['label']}"] = style.r_half(float(np.mean(s["values"])), 2)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
