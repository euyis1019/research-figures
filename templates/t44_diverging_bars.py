"""T44 · Atomic signed diverging delta bars from an explicit zero baseline.
Single-concept template wrapping figkit.charts.diverging_bars(): horizontal signed bars
extending +/- from 0 with optional error bars, sign-coded semantic colors, and exact signed
outside-tip readouts."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "tasks": {"type": "list[str]", "required": True, "desc": "Category / task labels"},
    "deltas": {"type": "list[float]", "required": True, "desc": "Signed delta values"},
    "errors": {"type": "list[float]", "required": False, "desc": "Optional symmetric error-bar half-widths"},
    "ref": {"type": "float", "required": False, "desc": "Zero / reference baseline value (default: 0.0)"},
    "orient": {"type": "str", "required": False, "desc": "Bar orientation: 'h' or 'v'"},
    "fmt_nd": {"type": "int", "required": False, "desc": "Decimal places for tip labels"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Panel title"},
}


def default_data() -> dict:
    return {
        "tasks": [
            "Math reasoning",
            "Code synthesis",
            "Long-context QA",
            "OOD robustness",
            "Multilingual",
            "Format strict",
            "Latency budget",
        ],
        "deltas": [7.4, 5.8, 4.6, 3.2, 1.4, -1.8, -3.5],
        "errors": [0.8, 0.7, 0.6, 0.9, 0.5, 0.6, 0.7],
        "ref": 0.0,
        "orient": "h",
        "fmt_nd": 1,
        "xlabel": r"signed change vs. baseline $\Delta$ (pp)",
        "title": "Per-capability gains and regressions",
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    lower = {k.lower(): k for k in cols}
    tk = next((lower[c] for c in ("task", "tasks", "label", "labels", "category", "name") if c in lower), None)
    dk = next((lower[c] for c in ("delta", "deltas", "value", "values", "change") if c in lower), None)
    ek = next((lower[c] for c in ("error", "errors", "err", "se", "std", "ci") if c in lower), None)
    if tk is None or dk is None:
        keys = list(cols)
        if len(keys) >= 2:
            tk, dk = keys[0], keys[1]
            ek = keys[2] if len(keys) >= 3 else None
        else:
            raise ValueError(f"Diverging bar CSV needs at least 2 columns; got {keys}")
    return {
        "tasks": [str(v) for v in cols[tk]],
        "deltas": cols[dk],
        "errors": cols[ek] if ek is not None else None,
    }


def _normalize(d: dict) -> dict:
    n = len(d["tasks"])
    if n == 0 or len(d["deltas"]) != n:
        raise ValueError(f"tasks ({n}) and deltas ({len(d['deltas'])}) must have equal non-zero length")
    if d.get("errors") is not None and len(d["errors"]) != n:
        raise ValueError(f"errors length ({len(d['errors'])}) must match tasks ({n})")
    if d.get("orient", "h") not in ("h", "v"):
        raise ValueError("orient must be 'h' or 'v'")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Signed diverging delta bars extending +/- from zero with outside-tip values."""
    d = adapt_data(data)
    deltas = np.asarray(d["deltas"], dtype=float)
    errs = None if d.get("errors") is None else np.asarray(d["errors"], dtype=float)

    fig, ax = plt.subplots(figsize=style.figsize(2.85))
    fig.subplots_adjust(left=0.22, right=0.96, bottom=0.19, top=0.87)

    stats = charts.diverging_bars(
        ax,
        d["tasks"],
        deltas,
        errors=errs,
        orient=d.get("orient", "h"),
        fmt_nd=int(d.get("fmt_nd", 1)),
        show_values=True,
        ref=float(d.get("ref", 0.0)),
        fontsize=7.0,
    )
    ax.set_xlabel(d["xlabel"])
    ax.set_title(d["title"])
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
