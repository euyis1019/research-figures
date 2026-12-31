"""T37 · Atomic ROC diagnostic curves with 95% CI bands and isolated reference.
Single-concept template wrapping figkit.charts.roc_panel(): multi-model ROC curves with
trapezoidal AUC readouts, translucent 95% confidence bands, chance diagonal, and hollow-diamond
dashed isolated reference curve (`is_ref=True`)."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "curves": {
        "type": "list[dict]",
        "required": True,
        "desc": "Curve dicts with label, fpr, tpr, and optional tpr_lo, tpr_hi, color, is_ref, lw",
    },
    "show_chance": {"type": "bool", "required": False, "desc": "Draw dashed random-chance diagonal (default True)"},
    "fill_ci": {"type": "bool", "required": False, "desc": "Render translucent CI bands when tpr_lo/tpr_hi present"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T37."""
    fpr = np.linspace(0.0, 1.0, 120)
    tpr_ours = np.clip(fpr ** 0.17, 0.0, 1.0)
    tpr_dpo = np.clip(fpr ** 0.28, 0.0, 1.0)
    tpr_sft = np.clip(fpr ** 0.42, 0.0, 1.0)
    tpr_ref = np.clip(fpr ** 0.23, 0.0, 1.0)
    band = 0.032 * np.sin(np.pi * fpr) ** 0.6

    return {
        "curves": [
            {
                "label": "Ours",
                "fpr": io.json_ready(fpr),
                "tpr": io.json_ready(tpr_ours),
                "tpr_lo": io.json_ready(np.clip(tpr_ours - band, 0.0, 1.0)),
                "tpr_hi": io.json_ready(np.clip(tpr_ours + band, 0.0, 1.0)),
                "is_ref": False,
            },
            {
                "label": "DPO",
                "fpr": io.json_ready(fpr),
                "tpr": io.json_ready(tpr_dpo),
                "tpr_lo": io.json_ready(np.clip(tpr_dpo - band * 1.1, 0.0, 1.0)),
                "tpr_hi": io.json_ready(np.clip(tpr_dpo + band * 1.1, 0.0, 1.0)),
                "is_ref": False,
            },
            {
                "label": "SFT",
                "fpr": io.json_ready(fpr),
                "tpr": io.json_ready(tpr_sft),
                "is_ref": False,
            },
            {
                "label": "Ref-V4†",
                "fpr": io.json_ready(fpr),
                "tpr": io.json_ready(tpr_ref),
                "is_ref": True,
            },
        ],
        "show_chance": True,
        "fill_ci": True,
        "xlabel": "False positive rate",
        "ylabel": "True positive rate",
        "title": "Detection ROC curves (AUC in legend)",
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 2:
        raise ValueError(f"T37 CSV requires fpr column plus >= 1 tpr column, got {names}")
    f_key = next((k for k in ("fpr", "x", "fp_rate") if k in cols), names[0])
    fpr = [float(v) for v in cols[f_key]]

    grouped: dict[str, dict] = {}
    order: list[str] = []
    for col in names:
        if col == f_key:
            continue
        base, field = col, "tpr"
        for suf, target in (("_lo", "tpr_lo"), ("_hi", "tpr_hi")):
            if col.endswith(suf) and len(col) > len(suf):
                base, field = col[:-len(suf)], target
                break
        if base not in grouped:
            grouped[base] = {
                "label": base,
                "fpr": fpr,
                "is_ref": base.endswith("†") or base.lower().startswith("ref"),
            }
            order.append(base)
        grouped[base][field] = [float(v) for v in cols[col]]

    curves = [grouped[k] for k in order if "tpr" in grouped[k]]
    if not curves:
        raise ValueError(f"T37 CSV found no TPR columns in {names}")
    return {"curves": curves}


def _normalize(d: dict) -> dict:
    curves = d.get("curves")
    if not isinstance(curves, list) or len(curves) == 0:
        raise ValueError("curves must be a non-empty list of ROC curve dicts")
    clean = []
    for idx, spec in enumerate(curves):
        if not isinstance(spec, dict) or "fpr" not in spec or "tpr" not in spec:
            raise ValueError(f"curves[{idx}] must be a dict with 'fpr' and 'tpr'")
        fpr = np.asarray(spec["fpr"], dtype=float)
        tpr = np.asarray(spec["tpr"], dtype=float)
        if fpr.ndim != 1 or len(fpr) < 2 or tpr.shape != fpr.shape:
            raise ValueError(f"curves[{idx}] fpr ({fpr.shape}) and tpr ({tpr.shape}) must match with >= 2 points")
        if not (np.all(np.isfinite(fpr)) and np.all(np.isfinite(tpr))):
            raise ValueError(f"curves[{idx}] fpr and tpr must contain finite values")
        if np.any((fpr < 0) | (fpr > 1)) or np.any((tpr < 0) | (tpr > 1)):
            raise ValueError(f"curves[{idx}] fpr and tpr values must lie in [0, 1]")
        item = {
            "label": str(spec.get("label", f"Model {idx + 1}")),
            "fpr": [float(v) for v in fpr],
            "tpr": [float(v) for v in tpr],
            "is_ref": bool(spec.get("is_ref", False)),
        }
        has_lo = spec.get("tpr_lo") is not None
        has_hi = spec.get("tpr_hi") is not None
        if has_lo != has_hi:
            raise ValueError(f"curves[{idx}] must supply both tpr_lo and tpr_hi together")
        if has_lo and has_hi:
            lo = np.asarray(spec["tpr_lo"], dtype=float)
            hi = np.asarray(spec["tpr_hi"], dtype=float)
            if lo.shape != fpr.shape or hi.shape != fpr.shape or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
                raise ValueError(f"curves[{idx}] tpr_lo/tpr_hi must be finite arrays matching fpr")
            item["tpr_lo"] = [float(v) for v in lo]
            item["tpr_hi"] = [float(v) for v in hi]
        if spec.get("color") is not None:
            item["color"] = str(spec["color"])
        if spec.get("lw") is not None:
            item["lw"] = float(spec["lw"])
        clean.append(item)
    d["curves"] = clean
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T37 data."""
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """ROC diagnostic curves with 95% CI bands, AUC readouts, and isolated reference."""
    d = adapt_data(data)

    default_cols = [style.BLUE, style.TEAL, style.ORANGE, style.NAVY, style.PURPLE]
    curves = []
    for idx, spec in enumerate(d["curves"]):
        is_ref = bool(spec.get("is_ref", False))
        col = spec.get("color") or (style.NAVY if is_ref else default_cols[idx % len(default_cols)])
        entry = {
            "label": spec["label"],
            "fpr": spec["fpr"],
            "tpr": spec["tpr"],
            "color": col,
            "is_ref": is_ref,
        }
        if "tpr_lo" in spec and "tpr_hi" in spec:
            entry["tpr_lo"] = spec["tpr_lo"]
            entry["tpr_hi"] = spec["tpr_hi"]
        if "lw" in spec:
            entry["lw"] = spec["lw"]
        curves.append(entry)

    fig, ax = plt.subplots(figsize=(round(style.venue_width() * 0.64, 2), 2.85))
    fig.subplots_adjust(left=0.15, right=0.95, bottom=0.19, top=0.87)

    summary = charts.roc_panel(
        ax, curves,
        show_chance=bool(d.get("show_chance", True)),
        fill_ci=bool(d.get("fill_ci", True)),
        xlabel=d.get("xlabel", "False positive rate"),
        ylabel=d.get("ylabel", "True positive rate"),
        fontsize=6.8,
    )
    ax.set_title(d.get("title", "Detection ROC curves (AUC in legend)"))

    stats = {f"auc_{item['label']}": style.r_half(item["auc"], 3) for item in summary}
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
