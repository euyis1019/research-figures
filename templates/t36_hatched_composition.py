"""T36 · Atomic print-safe hatched 100% stacked composition chart.
Single-concept template wrapping figkit.charts.stacked_composition(): normalized 100% stacked
bars with grayscale-safe hatch encoding, WCAG-AA auto-ink labels (or clean pill badges over
hatched regions), and compact top legend."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "regimes": {"type": "list[str]", "required": True, "desc": "Bar category names along x-axis"},
    "segments": {"type": "matrix", "required": True, "desc": "2D non-negative matrix of shape (n_regimes, n_segments)"},
    "segment_labels": {"type": "list[str]", "required": True, "desc": "Legend labels matching columns of segments"},
    "colors": {"type": "list[str]", "required": False, "desc": "Optional custom hex/color list matching segment_labels"},
    "hatches": {"type": "list[str]", "required": False, "desc": "Optional hatch pattern list matching segment_labels"},
    "normalize": {"type": "bool", "required": False, "desc": "Normalize each bar row to 100% (default True)"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T36."""
    return {
        "regimes": ["Base", "SFT", "DPO", "Ours"],
        "segments": [
            [46.0, 29.0, 25.0],
            [54.0, 25.0, 21.0],
            [64.0, 19.0, 17.0],
            [78.0, 12.0, 10.0],
        ],
        "segment_labels": ["Grounded", "Shortcut", "Error"],
        "colors": None,
        "hatches": ["", "///", "..."],
        "normalize": True,
        "ylabel": "response share (%)",
        "xlabel": "training regime",
        "title": "Error and grounding composition breakdown",
    }


def _csv_to_data(path) -> dict:
    mat = io.load_csv_matrix(path)
    return {
        "regimes": mat["row_labels"],
        "segment_labels": mat["col_labels"],
        "segments": mat["values"],
        "colors": None,
        "hatches": None,
    }


def _normalize(d: dict) -> dict:
    regimes = [str(v) for v in d.get("regimes", [])]
    seg_labels = [str(v) for v in d.get("segment_labels", [])]
    arr = np.asarray(d.get("segments", []), dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"segments must be a non-empty 2D matrix, got shape {arr.shape}")
    if len(regimes) != arr.shape[0]:
        raise ValueError(f"regimes length ({len(regimes)}) must match segments rows ({arr.shape[0]})")
    if len(seg_labels) != arr.shape[1]:
        raise ValueError(f"segment_labels length ({len(seg_labels)}) must match segments cols ({arr.shape[1]})")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("segments must contain finite non-negative numbers")
    if bool(d.get("normalize", True)) and np.any(arr.sum(axis=1) <= 0):
        raise ValueError("Every row in segments must have a positive sum when normalize=True")
    if d.get("colors") is not None and len(d["colors"]) != arr.shape[1]:
        raise ValueError(f"colors length ({len(d['colors'])}) must match segment_labels ({arr.shape[1]})")
    if d.get("hatches") is not None and len(d["hatches"]) != arr.shape[1]:
        raise ValueError(f"hatches length ({len(d['hatches'])}) must match segment_labels ({arr.shape[1]})")
    d["regimes"] = regimes
    d["segment_labels"] = seg_labels
    d["segments"] = arr.tolist()
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T36 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "segment_labels" in raw and len(raw["segment_labels"]) != len(default_data()["segment_labels"]):
            raw.setdefault("colors", None)
            raw.setdefault("hatches", None)
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Print-safe hatched 100% stacked composition breakdown across regimes."""
    d = adapt_data(data)
    segments = np.asarray(d["segments"], dtype=float)
    n_seg = segments.shape[1]

    default_cols = [style.BLUES[2], style.GRAY, style.REDS[0], style.TEAL, style.GOLD]
    default_hatches = ["", "///", "...", "xxx", "\\\\\\"]
    colors = d["colors"] if d.get("colors") is not None else [default_cols[j % len(default_cols)] for j in range(n_seg)]
    hatches = d["hatches"] if d.get("hatches") is not None else [default_hatches[j % len(default_hatches)] for j in range(n_seg)]

    fig, ax = plt.subplots(figsize=style.figsize(2.75))
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.19, top=0.87)

    res = charts.stacked_composition(
        ax,
        d["regimes"],
        segments,
        segment_labels=d["segment_labels"],
        colors=colors,
        hatches=hatches,
        width=0.50,
        normalize=bool(d.get("normalize", True)),
        fontsize=6.9,
        show_legend=True,
    )
    ax.set_ylabel(d.get("ylabel", "response share (%)"))
    ax.set_xlabel(d.get("xlabel", "training regime"))
    ax.set_title(d.get("title", "Error and grounding composition breakdown"))

    stats = {
        "base_grounded_pct": style.r_half(float(res["shares"][0, 0]), 1),
        "ours_grounded_pct": style.r_half(float(res["shares"][-1, 0]), 1),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
