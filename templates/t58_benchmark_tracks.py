"""T58 · Atomic normalized benchmark tracks with target ticks and near-zero dots.
Single-concept template wrapping figkit.charts.benchmark_tracks(): equal-length 0-100%
horizontal tracks with vertical matched-control tick marks, aligned right-side numeric columns,
honest near-zero dots on the zero spine, and isolated hollow reference row."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "labels": {"type": "list[str]", "required": True, "desc": "Unique row labels (models/tasks)"},
    "values": {"type": "list[float]", "required": True, "desc": "Primary scores in [0, 100] (or [0, 1])"},
    "targets": {"type": "list[float]", "required": False, "desc": "Optional per-row baseline/control target values"},
    "near_zero_thresh": {"type": "float", "required": False, "desc": "Cutoff below which values render as honest dots (default 2.0)"},
    "reference": {"type": "str", "required": False, "desc": "Optional row label isolated at bottom with hollow bar"},
    "groups": {"type": "list[str]", "required": False, "desc": "Optional per-row group label for subtle row shading"},
    "colors": {"type": "list[str]", "required": False, "desc": "Optional per-row hex color list"},
    "value_label": {"type": "str", "required": False, "desc": "Legend label for primary bars"},
    "target_label": {"type": "str", "required": False, "desc": "Legend label for target tick marks"},
    "column_labels": {"type": "list[str]", "required": False, "shape": (2,), "desc": "Optional [value_col, target_col] right-side headers"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T58."""
    return {
        "labels": ["Model A", "Model B", "Model C", "Model D", "Model E", "Holdout"],
        "values": [95.4, 82.2, 68.5, 41.3, 1.4, 73.8],
        "targets": [5.7, 8.9, 4.4, 10.8, 5.3, 10.2],
        "near_zero_thresh": 2.0,
        "reference": "Holdout",
        "groups": None,
        "colors": None,
        "value_label": "Targeted edit",
        "target_label": "Matched control",
        "column_labels": ["Edit", "Control"],
        "xlabel": "Flip rate (%)",
        "title": "Normalized benchmark tracks against matched control",
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 2:
        raise ValueError(f"T58 CSV requires label and value columns, got {names}")
    l_key = next((k for k in ("label", "model", "name", "task") if k in cols), names[0])
    v_key = next((k for k in ("value", "score", "edit", "rate") if k in cols and k != l_key), names[1])
    t_key = next((k for k in ("target", "baseline", "control", "ref") if k in cols and k not in (l_key, v_key)), None)
    g_key = next((k for k in ("group", "family") if k in cols), None)
    return {
        "labels": [str(v) for v in cols[l_key]],
        "values": [float(v) for v in cols[v_key]],
        "targets": [float(v) for v in cols[t_key]] if t_key is not None else None,
        "groups": [str(v) for v in cols[g_key]] if g_key is not None else None,
        "reference": None,
        "colors": None,
        "column_labels": [v_key.capitalize(), t_key.capitalize()] if t_key is not None else None,
    }


def _normalize(d: dict) -> dict:
    labels = [str(v) for v in d.get("labels", [])]
    n = len(labels)
    if n < 1 or len(set(labels)) != n or any(not l.strip() for l in labels):
        raise ValueError("labels must be unique non-empty strings")
    vals = np.asarray(d.get("values", []), dtype=float)
    if vals.shape != (n,) or not np.isfinite(vals).all():
        raise ValueError(f"values ({vals.shape}) must be finite and match labels ({n})")
    nz = float(d.get("near_zero_thresh", 2.0))
    targets = None if d.get("targets") is None else np.asarray(d["targets"], dtype=float)
    if targets is not None and (targets.shape != (n,) or not np.isfinite(targets).all()):
        raise ValueError(f"targets ({targets.shape}) must be finite and match labels ({n})")

    max_v = float(vals.max()) if targets is None else float(max(vals.max(), targets.max()))
    hi_bound = 1.0 if (max_v <= 1.0 + 1e-9 and nz <= 1.0) else 100.0
    if np.any((vals < 0) | (vals > hi_bound)):
        raise ValueError(f"values must lie in [0, {hi_bound:g}]")
    if targets is not None and np.any((targets < 0) | (targets > hi_bound)):
        raise ValueError(f"targets must lie in [0, {hi_bound:g}]")

    ref = d.get("reference")
    if ref is not None:
        ref = str(ref)
        if ref not in labels or n == 1:
            raise ValueError(f"reference {ref!r} must match one existing label with >= 1 core row")
        d["reference"] = ref
    if d.get("groups") is not None and len(d["groups"]) != n:
        raise ValueError(f"groups length ({len(d['groups'])}) must match labels ({n})")
    if d.get("colors") is not None and len(d["colors"]) != n:
        raise ValueError(f"colors length ({len(d['colors'])}) must match labels ({n})")
    if d.get("column_labels") is not None:
        if targets is None or len(d["column_labels"]) != 2:
            raise ValueError("column_labels requires targets and exactly 2 header strings")
        d["column_labels"] = [str(c) for c in d["column_labels"]]

    d["labels"] = labels
    d["values"] = [float(v) for v in vals]
    if targets is not None:
        d["targets"] = [float(v) for v in targets]
    d["near_zero_thresh"] = nz
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T58 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "labels" in raw and len(raw["labels"]) != len(default_data()["labels"]):
            raw.setdefault("targets", None)
            raw.setdefault("reference", None)
            raw.setdefault("groups", None)
            raw.setdefault("colors", None)
            if raw.get("targets") is None:
                raw.setdefault("column_labels", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Equal-length 0-100% benchmark tracks with target ticks and honest near-zero dots."""
    d = adapt_data(data)

    fig, ax = plt.subplots(figsize=style.figsize(2.90))
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.18, top=0.88)

    col_labs = tuple(d["column_labels"]) if d.get("column_labels") is not None else None
    res = charts.benchmark_tracks(
        ax,
        d["labels"],
        d["values"],
        targets=d.get("targets"),
        near_zero_thresh=float(d.get("near_zero_thresh", 2.0)),
        colors=d.get("colors"),
        reference=d.get("reference"),
        value_label=d.get("value_label", "Targeted edit"),
        target_label=d.get("target_label", "Matched control"),
        xlabel=d.get("xlabel", "Flip rate (%)"),
        groups=d.get("groups"),
        column_labels=col_labs,
        fontsize=7.6,
    )
    ax.set_title(d.get("title", "Normalized benchmark tracks against matched control"), pad=6)

    stats = {
        "cohort": int(res["cohort"]),
        "mean": style.r_half(float(res["mean"]), 2),
        "n_near_zero": int(np.sum(res["points"])),
    }
    if res["above"] is not None:
        stats["above_target"] = int(res["above"])
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
