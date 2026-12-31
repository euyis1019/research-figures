"""T38 · Atomic calibration / reliability diagram with ECE gap shading.
Single-concept template wrapping figkit.charts.calibration_panel(): reliability curves against
the perfect-calibration diagonal, shaded miscalibration gap, compact ECE infobox, and isolated
reference curve."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "bins_conf": {"type": "list[float]", "required": True, "desc": "Predicted confidence bin centers in [0, 1]"},
    "curves": {
        "type": "list[dict]",
        "required": True,
        "desc": "Curve dicts with label, acc (matching bins_conf), and optional weights, color, marker, is_ref",
    },
    "show_diagonal": {"type": "bool", "required": False, "desc": "Draw perfect-calibration diagonal (default True)"},
    "shade_gap_idx": {"type": "int", "required": False, "desc": "Optional curve index whose miscalibration gap is shaded"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T38."""
    return {
        "bins_conf": [0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 0.95],
        "curves": [
            {"label": "Ours", "acc": [0.11, 0.24, 0.39, 0.54, 0.69, 0.83, 0.93], "marker": "o", "is_ref": False},
            {"label": "SFT", "acc": [0.09, 0.20, 0.31, 0.43, 0.56, 0.70, 0.81], "marker": "s", "is_ref": False},
            {"label": "Ref-V4†", "acc": [0.10, 0.22, 0.36, 0.50, 0.64, 0.78, 0.88], "is_ref": True},
        ],
        "show_diagonal": True,
        "shade_gap_idx": 1,
        "xlabel": "Predicted confidence",
        "ylabel": "Observed accuracy",
        "title": "Confidence calibration (reliability diagram)",
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 2:
        raise ValueError(f"T38 CSV requires confidence column plus >= 1 accuracy column, got {names}")
    c_key = next((k for k in ("bins_conf", "conf", "confidence", "x") if k in cols), names[0])
    bins_conf = [float(v) for v in cols[c_key]]
    curves = []
    for col in names:
        if col == c_key:
            continue
        curves.append({
            "label": col,
            "acc": [float(v) for v in cols[col]],
            "is_ref": col.endswith("†") or col.lower().startswith("ref"),
        })
    if not curves:
        raise ValueError(f"T38 CSV found no accuracy curve columns in {names}")
    return {
        "bins_conf": bins_conf,
        "curves": curves,
        "shade_gap_idx": 1 if len(curves) > 1 else 0,
    }


def _normalize(d: dict) -> dict:
    conf = np.asarray(d.get("bins_conf", []), dtype=float)
    if conf.ndim != 1 or len(conf) < 2 or not np.all(np.isfinite(conf)):
        raise ValueError("bins_conf must be a finite 1D list with >= 2 bins")
    if np.any((conf < 0) | (conf > 1)):
        raise ValueError("bins_conf values must lie in [0, 1]")
    n = len(conf)

    curves = d.get("curves")
    if not isinstance(curves, list) or len(curves) == 0:
        raise ValueError("curves must be a non-empty list of curve dicts")
    clean = []
    for idx, spec in enumerate(curves):
        if not isinstance(spec, dict) or "acc" not in spec:
            raise ValueError(f"curves[{idx}] must be a dict containing 'acc'")
        acc = np.asarray(spec["acc"], dtype=float)
        if acc.shape != (n,) or not np.all(np.isfinite(acc)) or np.any((acc < 0) | (acc > 1)):
            raise ValueError(f"curves[{idx}]['acc'] must have length {n} with finite values in [0, 1]")
        item = {
            "label": str(spec.get("label", f"Model {idx + 1}")),
            "acc": [float(v) for v in acc],
            "is_ref": bool(spec.get("is_ref", False)),
        }
        if spec.get("weights") is not None:
            w = np.asarray(spec["weights"], dtype=float)
            if w.shape != (n,) or not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
                raise ValueError(f"curves[{idx}]['weights'] must have length {n}, non-negative, positive sum")
            item["weights"] = [float(v) for v in w]
        if spec.get("color") is not None:
            item["color"] = str(spec["color"])
        if spec.get("marker") is not None:
            item["marker"] = str(spec["marker"])
        clean.append(item)

    if d.get("shade_gap_idx") is not None:
        si = int(d["shade_gap_idx"])
        if not (0 <= si < len(clean)):
            raise ValueError(f"shade_gap_idx {si} out of bounds for {len(clean)} curves")
        d["shade_gap_idx"] = si

    d["bins_conf"] = [float(v) for v in conf]
    d["curves"] = clean
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T38 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "curves" in raw and "shade_gap_idx" not in raw:
            n_c = len(raw["curves"])
            if n_c < 2:
                raw["shade_gap_idx"] = 0 if n_c == 1 else None
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Reliability / calibration diagram with ECE gap shading and diagonal reference."""
    d = adapt_data(data)
    bins_conf = np.asarray(d["bins_conf"], dtype=float)

    default_cols = [style.BLUE, style.ORANGE, style.NAVY, style.TEAL, style.PURPLE]
    default_mks = ["o", "s", "D", "^"]
    curves = []
    for idx, spec in enumerate(d["curves"]):
        is_ref = bool(spec.get("is_ref", False))
        col = spec.get("color") or (style.NAVY if is_ref else default_cols[idx % len(default_cols)])
        entry = {
            "label": spec["label"],
            "acc": spec["acc"],
            "color": col,
            "is_ref": is_ref,
        }
        if spec.get("marker") is not None:
            entry["marker"] = spec["marker"]
        elif not is_ref:
            entry["marker"] = default_mks[idx % len(default_mks)]
        if "weights" in spec:
            entry["weights"] = spec["weights"]
        curves.append(entry)

    fig, ax = plt.subplots(figsize=(round(style.venue_width() * 0.64, 2), 2.85))
    fig.subplots_adjust(left=0.15, right=0.95, bottom=0.19, top=0.87)

    summary = charts.calibration_panel(
        ax, bins_conf, curves,
        show_diagonal=bool(d.get("show_diagonal", True)),
        shade_gap_idx=d.get("shade_gap_idx"),
        legend_loc="upper left",
        xlabel=d.get("xlabel", "Predicted confidence"),
        ylabel=d.get("ylabel", "Observed accuracy"),
        fontsize=6.9,
    )

    shown = summary[:2]
    max_lab = max(len(item["label"]) for item in shown)
    ece_lines = [
        f"ECE ({item['label']}){' ' * (max_lab - len(item['label']))} = {style.fmt_num(item['ece'], 3)}"
        for item in shown
    ]
    ax.text(
        0.96, 0.06,
        "\n".join(ece_lines),
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=6.8, color=style.INK, bbox=style.infobox(),
    )
    ax.set_title(d.get("title", "Confidence calibration (reliability diagram)"))

    stats = {}
    for item in summary:
        key = "ece_" + item["label"].lower().replace(" ", "_")
        stats[key] = style.r_half(item["ece"], 4)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
