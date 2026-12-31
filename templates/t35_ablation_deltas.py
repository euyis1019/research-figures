"""T35 · Atomic component ablation with drop-delta arrows.
Single-concept template wrapping figkit.charts.ablation_deltas(): alpha-graduated blue
completeness bars, full-model reference dashed line, exact signed drop arrows clearing error
bars, and WCAG-contrasting in-bar value readouts."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from figkit import charts, io


DATA_SCHEMA = {
    "variants": {"type": "list[str]", "required": True, "desc": "Ablation variant labels (index 0 = full/baseline model)"},
    "scores": {"type": "list[float]", "required": True, "desc": "Metric scores matching variants"},
    "errs": {"type": "list[float]", "required": False, "desc": "Optional symmetric error-bar half-widths"},
    "alphas": {"type": "list[float]", "required": False, "desc": "Optional bar opacities in (0, 1]"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
    "ylim": {"type": "list[float]", "required": False, "desc": "Optional [ymin, ymax] override"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T35."""
    return {
        "variants": ["Full\n(ours)", "w/o\nAlign", "w/o\nGate", "w/o\nAux", "Base\nonly"],
        "scores": [86.4, 83.1, 81.8, 84.5, 78.2],
        "errs": [0.6, 0.7, 0.8, 0.7, 0.9],
        "alphas": [1.0, 0.78, 0.62, 0.86, 0.38],
        "ylabel": "F1 score (%)",
        "xlabel": "ablation variant",
        "title": "Component ablation and drop from full model",
        "ylim": None,
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 2:
        raise ValueError(f"T35 CSV requires variant and score columns, got {names}")
    v_key = next((k for k in ("variant", "variants", "label", "name") if k in cols), names[0])
    s_key = next((k for k in ("score", "scores", "f1", "acc", "value") if k in cols), names[1])
    e_key = next((k for k in ("err", "errs", "std", "ci", "se") if k in cols), None)
    a_key = next((k for k in ("alpha", "alphas") if k in cols), None)
    return {
        "variants": [str(v).replace("\\n", "\n") for v in cols[v_key]],
        "scores": [float(v) for v in cols[s_key]],
        "errs": [float(v) for v in cols[e_key]] if e_key is not None else None,
        "alphas": [float(v) for v in cols[a_key]] if a_key is not None else None,
        "ylim": None,
    }


def _normalize(d: dict) -> dict:
    variants = [str(v) for v in d.get("variants", [])]
    n = len(variants)
    if n < 2:
        raise ValueError("variants must contain at least 2 entries (full model + >=1 ablation)")
    scores = np.asarray(d.get("scores", []), dtype=float)
    if scores.shape != (n,) or not np.all(np.isfinite(scores)):
        raise ValueError(f"scores ({scores.shape}) must be finite and match variants ({n})")
    if d.get("errs") is not None:
        errs = np.asarray(d["errs"], dtype=float)
        if errs.shape != (n,) or not np.all(np.isfinite(errs)) or np.any(errs < 0):
            raise ValueError(f"errs must have length {n} with finite non-negative values")
        d["errs"] = [float(v) for v in errs]
    if d.get("alphas") is not None:
        alphas = np.asarray(d["alphas"], dtype=float)
        if alphas.shape != (n,) or not np.all(np.isfinite(alphas)) or np.any((alphas <= 0) | (alphas > 1)):
            raise ValueError(f"alphas must have length {n} with values in (0, 1]")
        d["alphas"] = [float(v) for v in alphas]
    d["variants"] = variants
    d["scores"] = [float(v) for v in scores]
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T35 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "variants" in raw and len(raw["variants"]) != len(default_data()["variants"]):
            raw.setdefault("errs", None)
            raw.setdefault("alphas", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Alpha-graduated component ablation bars with exact signed drop arrows."""
    d = adapt_data(data)
    variants = d["variants"]
    scores = np.asarray(d["scores"], dtype=float)
    errs = None if d.get("errs") is None else np.asarray(d["errs"], dtype=float)

    if d.get("alphas") is not None:
        alphas = d["alphas"]
    else:
        s_min, s_max = float(scores.min()), float(scores.max())
        s_span = max(s_max - s_min, 1e-6)
        alphas = [float(0.38 + 0.62 * (s - s_min) / s_span) for s in scores]

    base_rgb = to_rgba(style.BLUE)[:3]
    bar_cols = [(*base_rgb, a) for a in alphas]
    x = np.arange(len(variants))

    fig, ax = plt.subplots(figsize=style.figsize(2.75))
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.22, top=0.87)

    bars = ax.bar(
        x, scores, width=0.56, yerr=errs, color=bar_cols,
        edgecolor=style.INK, linewidth=0.7,
        error_kw=dict(ecolor=style.INK, elinewidth=0.85, capsize=0),
        zorder=3,
    )

    err_pad = errs if errs is not None else np.zeros_like(scores)
    lo_b = float((scores - err_pad).min())
    hi_b = float((scores + err_pad).max())
    if d.get("ylim") is not None:
        y0, y1 = float(d["ylim"][0]), float(d["ylim"][1])
    elif lo_b >= 76.0 and hi_b <= 88.0:
        y0, y1 = 71.5, 92.5
    else:
        span = max(hi_b - lo_b, 4.0)
        y0, y1 = lo_b - 0.60 * span, hi_b + 0.56 * span

    inbar_y = 73.2 if (y0 == 71.5 and y1 == 92.5) else (y0 + 0.08 * (y1 - y0))
    for bar, val, col in zip(bars, scores, bar_cols):
        tc = style.contrast_text(col)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            inbar_y,
            style.fmt_num(float(val), 1),
            ha="center", va="bottom", fontsize=7.0, color=tc, zorder=5,
        )

    ax.set_ylim(y0, y1)
    charts.ablation_deltas(
        ax, x[1:], scores[1:], float(scores[0]),
        yerr=errs[1:] if errs is not None else None,
        nd=1, fontsize=6.9,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(d.get("ylabel", "F1 score (%)"))
    ax.set_xlabel(d.get("xlabel", "ablation variant"))
    ax.set_title(d.get("title", "Component ablation and drop from full model"))

    stats = {
        "ablation_full": style.r_half(float(scores[0]), 1),
        "ablation_max_drop": style.r_half(float(np.min(scores[1:] - scores[0])), 1),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
