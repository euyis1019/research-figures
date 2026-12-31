"""T29 · Atomic multi-trajectory discrete state raster.
Single-concept template wrapping figkit.charts.state_raster(): pure-vector broken_barh raster
showing layer-by-layer discrete state transitions across items (0 = background, 1 = rival,
2 = target), with compact semantic legend."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from figkit import charts, io


DATA_SCHEMA = {
    "tracks": {
        "type": "matrix",
        "required": True,
        "desc": "2D integer state matrix of shape (n_items, n_steps): 0=background, 1=state1, 2=state2",
    },
    "state_labels": {
        "type": "dict",
        "required": False,
        "desc": "Mapping from non-zero state integer (as string key) to legend label",
    },
    "x_start": {"type": "int", "required": False, "desc": "First x step index (default 1)"},
    "y_start": {"type": "int", "required": False, "desc": "First y item index (default 1)"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
    "xticks": {"type": "list[int]", "required": False, "desc": "Optional explicit x-tick positions"},
    "yticks": {"type": "list[int]", "required": False, "desc": "Optional explicit y-tick positions"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T29."""
    rng = np.random.default_rng(20)
    n_items, n_layers = 16, 28
    tracks = np.zeros((n_items, n_layers), dtype=int)
    for i in range(n_items):
        onset_rival = int(rng.integers(5, 11))
        onset_target = int(rng.integers(12, 19))
        tracks[i, onset_rival:onset_target] = 1
        tracks[i, onset_target:] = 2
        if i % 4 == 3:
            tracks[i, onset_target + 4:onset_target + 6] = 1
    return {
        "tracks": io.json_ready(tracks),
        "state_labels": {"1": "rival top-1", "2": "target top-1"},
        "x_start": 1,
        "y_start": 1,
        "xlabel": "transformer layer",
        "ylabel": "prompt index",
        "title": "Per-prompt top-1 state trajectories across layers",
        "xticks": None,
        "yticks": None,
    }


def _csv_to_data(path) -> dict:
    mat = io.load_csv_matrix(path)
    vals = np.asarray(mat["values"], dtype=float)
    if not np.all(np.isfinite(vals)):
        raise ValueError("T29 CSV matrix contains non-finite values")
    return {
        "tracks": [[int(round(v)) for v in row] for row in vals.tolist()],
        "xticks": None,
        "yticks": None,
    }


def _normalize(d: dict) -> dict:
    arr = np.asarray(d.get("tracks", []), dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"tracks must be a non-empty 2D matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("tracks must contain only finite integer state codes")
    int_arr = np.rint(arr).astype(int)
    if not np.allclose(arr, int_arr):
        raise ValueError("tracks must contain integer state codes")
    d["tracks"] = int_arr.tolist()
    d["x_start"] = int(d.get("x_start", 1))
    d["y_start"] = int(d.get("y_start", 1))
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T29 data."""
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def draw(data=None):
    """Multi-trajectory broken_barh discrete state raster across layers."""
    d = adapt_data(data)
    tracks = np.asarray(d["tracks"], dtype=int)
    n_items, n_steps = tracks.shape
    x_start = int(d["x_start"])
    y_start = int(d["y_start"])

    raw_labels = d.get("state_labels") or {"1": "rival top-1", "2": "target top-1"}
    palette = [style.GOLD, style.BLUE, style.TEAL, style.PURPLE, style.ORANGE]
    state_keys = sorted(int(k) for k in raw_labels.keys())
    state_colors = {s: palette[idx % len(palette)] for idx, s in enumerate(state_keys)}
    state_heights = {s: (0.44 if idx == 0 else 0.84) for idx, s in enumerate(state_keys)}

    fig, ax = plt.subplots(figsize=style.figsize(2.75))
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.19, top=0.84)

    stats = charts.state_raster(
        ax,
        tracks,
        state_colors=state_colors,
        state_heights=state_heights,
        x_start=x_start,
        y_start=y_start,
        xlabel=d.get("xlabel", "transformer layer"),
        ylabel=d.get("ylabel", "prompt index"),
    )

    if d.get("xticks") is not None:
        ax.set_xticks(d["xticks"])
    elif n_steps == 28 and x_start == 1:
        ax.set_xticks([1, 7, 14, 21, 28])
    else:
        step = max(1, n_steps // 4)
        ticks = list(range(x_start, x_start + n_steps, step))
        if ticks[-1] != x_start + n_steps - 1:
            ticks.append(x_start + n_steps - 1)
        ax.set_xticks(ticks)

    if d.get("yticks") is not None:
        ax.set_yticks(d["yticks"])
    elif n_items == 16 and y_start == 1:
        ax.set_yticks([1, 4, 8, 12, 16])
    else:
        step = max(1, n_items // 4)
        ticks = list(range(y_start, y_start + n_items, step))
        if ticks[-1] != y_start + n_items - 1:
            ticks.append(y_start + n_items - 1)
        ax.set_yticks(ticks)

    ax.set_title(d.get("title", "Per-prompt top-1 state trajectories across layers"))

    handles = [
        Patch(facecolor=state_colors[s], edgecolor="none", label=str(raw_labels[str(s)]))
        for s in state_keys
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=7.0, ncol=min(len(handles), 3))
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
