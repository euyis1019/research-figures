"""T43 · Atomic volcano plot with significance thresholds and repelled top-k labels.
Single-concept template wrapping figkit.charts.volcano_plot(): signed effect vs. -log10(p)
scatter with dashed cutoffs, muted non-significant cloud, directional hits, and non-overlapping
haloed leader-line annotations for top-k hits."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "x": {"type": "list[float]", "required": True, "desc": "Signed effect sizes (e.g. log2 FC or delta)"},
    "p": {"type": "list[float]", "required": True, "desc": "Positive p-values aligned with x"},
    "labels": {"type": "list[str]", "required": False, "desc": "Feature names aligned with x and p"},
    "x_thresh": {"type": "float", "required": False, "desc": "Absolute effect cutoff (default: 1.0)"},
    "p_thresh": {"type": "float", "required": False, "desc": "Significance p-value threshold (default: 0.05)"},
    "top_k": {"type": "int", "required": False, "desc": "Maximum number of top hits to annotate"},
    "xlabel": {"type": "str", "required": False, "desc": "Optional x-axis label override"},
    "ylabel": {"type": "str", "required": False, "desc": "Optional y-axis label override"},
    "title": {"type": "str", "required": False, "desc": "Panel title"},
}


def default_data() -> dict:
    rng = np.random.default_rng(34)
    n_bg = 96
    x_bg = rng.normal(0.0, 0.72, n_bg)
    p_bg = 10.0 ** (-rng.uniform(0.05, 1.55, n_bg))

    x_hits = np.array([2.35, 1.92, 1.64, 1.48, -2.20, -1.85, -1.52, -1.36])
    p_hits = np.array([1e-6, 4e-5, 2e-4, 9e-4, 3e-6, 6e-5, 3e-4, 1.5e-3])
    hit_names = ["Gate-16", "Attn-9", "MLP-20", "Head-11", "Bias-3", "Noise-2", "Prior-5", "Skip-1"]

    return {
        "x": io.json_ready(np.concatenate([x_bg, x_hits])),
        "p": io.json_ready(np.concatenate([p_bg, p_hits])),
        "labels": [f"F{i}" for i in range(n_bg)] + hit_names,
        "x_thresh": 1.0,
        "p_thresh": 0.05,
        "top_k": 6,
        "xlabel": None,
        "ylabel": None,
        "title": "Differential feature attribution (volcano plot)",
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    lower = {k.lower(): k for k in cols}
    xk = next((lower[c] for c in ("x", "effect", "log2fc", "delta", "fc") if c in lower), None)
    pk = next((lower[c] for c in ("p", "pvalue", "p_value", "pval", "q", "fdr") if c in lower), None)
    lk = next((lower[c] for c in ("label", "labels", "name", "feature", "gene") if c in lower), None)
    if xk is None or pk is None:
        raise ValueError(f"Volcano CSV must contain effect ('x'/'log2fc') and p-value ('p'/'pvalue') columns; got {list(cols)}")
    out = {"x": cols[xk], "p": cols[pk]}
    out["labels"] = [str(v) for v in cols[lk]] if lk is not None else [f"F{i}" for i in range(len(cols[xk]))]
    return out


def _normalize(d: dict) -> dict:
    x = np.asarray(d["x"], dtype=float)
    p = np.asarray(d["p"], dtype=float)
    if len(x) < 2 or len(x) != len(p):
        raise ValueError(f"x ({len(x)}) and p ({len(p)}) must have equal length >= 2")
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(p)) or np.any(p <= 0):
        raise ValueError("x must be finite and p must be strictly positive")
    if d.get("labels") is not None and len(d["labels"]) != len(x):
        raise ValueError(f"labels length ({len(d['labels'])}) must match x ({len(x)})")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Volcano plot of feature effect size vs. -log10(p) with repelled top-k labels."""
    d = adapt_data(data)
    x = np.asarray(d["x"], dtype=float)
    p = np.asarray(d["p"], dtype=float)

    fig, ax = plt.subplots(figsize=style.figsize(2.85))
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.19, top=0.87)

    kw = {}
    if d.get("xlabel"):
        kw["xlabel"] = d["xlabel"]
    if d.get("ylabel"):
        kw["ylabel"] = d["ylabel"]

    stats = charts.volcano_plot(
        ax,
        x,
        p,
        labels=d.get("labels"),
        x_thresh=float(d["x_thresh"]),
        p_thresh=float(d["p_thresh"]),
        top_k=int(d["top_k"]),
        fontsize=6.8,
        **kw,
    )
    ax.set_title(d["title"])
    ax.legend(loc="upper center", ncol=3, fontsize=6.8, columnspacing=0.9, handletextpad=0.35)
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
