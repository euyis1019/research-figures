"""T27 · Atomic zero-crossing polarity reversal CI dumbbell.
Single-concept template wrapping figkit.charts.polarity_dumbbell(): paired negative vs. positive
intervention responses across models with translucent 95% CI bars, zero reference line, and
hollow/dashed isolated reference row."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "labels": {"type": "list[str]", "required": True, "desc": "Row labels (models/conditions)"},
    "neg_vals": {"type": "list[float]", "required": True, "desc": "Negative-intervention point estimates"},
    "pos_vals": {"type": "list[float]", "required": True, "desc": "Positive-intervention point estimates"},
    "neg_ci": {"type": "list[float]", "required": False, "desc": "Optional 95% CI half-widths for neg_vals"},
    "pos_ci": {"type": "list[float]", "required": False, "desc": "Optional 95% CI half-widths for pos_vals"},
    "ref_idx": {"type": "int", "required": False, "desc": "Optional row index rendered as isolated hollow/dashed reference"},
    "group_seps": {"type": "list[float]", "required": False, "non_empty": False, "desc": "Optional horizontal group separator y positions"},
    "neg_label": {"type": "str", "required": False, "desc": "Legend label for negative condition"},
    "pos_label": {"type": "str", "required": False, "desc": "Legend label for positive condition"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
    "xlim": {"type": "list[float]", "required": False, "desc": "Optional [xmin, xmax] override"},
    "xticks": {"type": "list[float]", "required": False, "desc": "Optional explicit x-tick positions"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T27."""
    return {
        "labels": [
            "Model-A 7B",
            "Model-B 8B",
            "Model-C 9B",
            "Model-D 14B",
            "Model-E 27B",
            "Ref-V4†",
        ],
        "neg_vals": [-0.46, -0.38, -0.52, -0.44, -0.61, -0.33],
        "pos_vals": [0.41, 0.35, 0.48, 0.56, 0.64, 0.49],
        "neg_ci": [0.07, 0.08, 0.06, 0.07, 0.08, 0.09],
        "pos_ci": [0.06, 0.07, 0.07, 0.06, 0.07, 0.08],
        "ref_idx": 5,
        "group_seps": [2.5],
        "neg_label": r"suppress ($-\gamma$)",
        "pos_label": r"amplify ($+\gamma$)",
        "xlabel": r"logit shift $\Delta \ell$ (95% CI)",
        "title": "Bidirectional polarity reversal across models",
        "xlim": None,
        "xticks": None,
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 3:
        raise ValueError(f"T27 CSV requires label, neg, and pos columns, got {names}")
    l_key = next((k for k in ("label", "labels", "model", "name") if k in cols), names[0])
    n_key = next((k for k in ("neg", "neg_vals", "suppress") if k in cols), names[1])
    p_key = next((k for k in ("pos", "pos_vals", "amplify") if k in cols), names[2])
    nci_key = next((k for k in ("neg_ci", f"{n_key}_ci") if k in cols), None)
    pci_key = next((k for k in ("pos_ci", f"{p_key}_ci") if k in cols), None)
    return {
        "labels": [str(v) for v in cols[l_key]],
        "neg_vals": [float(v) for v in cols[n_key]],
        "pos_vals": [float(v) for v in cols[p_key]],
        "neg_ci": [float(v) for v in cols[nci_key]] if nci_key is not None else None,
        "pos_ci": [float(v) for v in cols[pci_key]] if pci_key is not None else None,
        "ref_idx": None,
        "group_seps": [],
        "xlim": None,
        "xticks": None,
    }


def _normalize(d: dict) -> dict:
    labels = [str(v) for v in d.get("labels", [])]
    n = len(labels)
    if n < 1:
        raise ValueError("labels must be non-empty")
    nv = np.asarray(d.get("neg_vals", []), dtype=float)
    pv = np.asarray(d.get("pos_vals", []), dtype=float)
    if nv.shape != (n,) or pv.shape != (n,):
        raise ValueError(f"neg_vals ({nv.shape}) and pos_vals ({pv.shape}) must match labels ({n})")
    if not (np.all(np.isfinite(nv)) and np.all(np.isfinite(pv))):
        raise ValueError("neg_vals and pos_vals must be finite")
    for ck in ("neg_ci", "pos_ci"):
        if d.get(ck) is not None:
            ci = np.asarray(d[ck], dtype=float)
            if ci.shape != (n,) or not np.all(np.isfinite(ci)) or np.any(ci < 0):
                raise ValueError(f"{ck} must have length {n} with finite non-negative values")
            d[ck] = [float(v) for v in ci]
    if d.get("ref_idx") is not None:
        ri = int(d["ref_idx"])
        if not (0 <= ri < n):
            raise ValueError(f"ref_idx {ri} out of bounds for {n} rows")
        d["ref_idx"] = ri
    d["labels"] = labels
    d["neg_vals"] = [float(v) for v in nv]
    d["pos_vals"] = [float(v) for v in pv]
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T27 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "labels" in raw and len(raw["labels"]) != len(default_data()["labels"]):
            raw.setdefault("neg_ci", None)
            raw.setdefault("pos_ci", None)
            raw.setdefault("ref_idx", None)
            raw.setdefault("group_seps", [])
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Zero-crossing polarity reversal dumbbell with 95% CIs and isolated reference."""
    d = adapt_data(data)
    neg_vals = np.asarray(d["neg_vals"], dtype=float)
    pos_vals = np.asarray(d["pos_vals"], dtype=float)
    neg_ci = None if d.get("neg_ci") is None else np.asarray(d["neg_ci"], dtype=float)
    pos_ci = None if d.get("pos_ci") is None else np.asarray(d["pos_ci"], dtype=float)

    fig, ax = plt.subplots(figsize=style.figsize(2.85))
    fig.subplots_adjust(left=0.17, right=0.96, bottom=0.19, top=0.86)

    stats = charts.polarity_dumbbell(
        ax,
        d["labels"],
        neg_vals,
        pos_vals,
        neg_ci=neg_ci,
        pos_ci=pos_ci,
        ref_idx=d.get("ref_idx"),
        group_seps=d.get("group_seps") or None,
        neg_label=d.get("neg_label", r"suppress ($-\gamma$)"),
        pos_label=d.get("pos_label", r"amplify ($+\gamma$)"),
        zero_line=True,
    )

    lo_x = float(np.min(neg_vals - (neg_ci if neg_ci is not None else 0.0)))
    hi_x = float(np.max(pos_vals + (pos_ci if pos_ci is not None else 0.0)))
    if d.get("xlim") is not None:
        ax.set_xlim(d["xlim"][0], d["xlim"][1])
    elif lo_x >= -0.75 and hi_x <= 0.78:
        ax.set_xlim(-0.85, 0.88)
    else:
        span = max(hi_x - lo_x, 0.4)
        ax.set_xlim(lo_x - 0.14 * span, hi_x + 0.24 * span)

    if d.get("xticks") is not None:
        ax.set_xticks(d["xticks"])
    elif lo_x >= -0.75 and hi_x <= 0.78 and d.get("xlim") is None:
        ax.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6])

    ax.set_xlabel(d.get("xlabel", r"logit shift $\Delta \ell$ (95% CI)"))
    ax.set_title(d.get("title", "Bidirectional polarity reversal across models"))
    ax.legend(loc="upper right", fontsize=7.0, ncol=1)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
