"""T15 · An inclusion matrix and its row means as an update-weight staircase.
Snapshot k includes updates 1 through k. The first snapshot precedes all updates."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import io


DATA_SCHEMA = {
    "n_snapshots": {"type": "int", "required": True, "desc": "Number of snapshots n (>= 3, default 6)"},
    "share_header": {"type": "str", "required": False, "desc": "Header above the fractional row-share column"},
    "xlabel_left": {"type": "str", "required": False, "desc": "Panel (a) x-axis caption"},
    "xlabel_right": {"type": "str", "required": False, "desc": "Panel (b) x-axis label"},
    "ylabel_right": {"type": "str", "required": False, "desc": "Panel (b) y-axis label"},
    "dense_label": {"type": "str", "required": False, "desc": "Annotation for dense linear-decay limit"},
    "titles": {"type": "list[str]", "required": False, "shape": (2,), "desc": "Two panel titles [(a), (b)]"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T15."""
    return {
        "n_snapshots": 6,
        "share_header": "Share",
        "xlabel_left": "Filled dots mark inherited updates",
        "xlabel_right": "Fraction of window elapsed",
        "ylabel_right": "Weight on update",
        "dense_label": "Dense limit\n(linear decay)",
        "titles": [
            "(a) Which updates enter each checkpoint?",
            "(b) Row means give the effective weights",
        ],
    }


def _normalize(d: dict) -> dict:
    n = d.get("n_snapshots")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise ValueError("n_snapshots must be an integer >= 3")
    n = int(n)
    if n < 3 or n > 12:
        raise ValueError(f"n_snapshots must lie in [3, 12], got {n}")
    if d.get("titles") is not None and len(d["titles"]) != 2:
        raise ValueError("titles must contain exactly 2 strings")
    d["n_snapshots"] = n
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ) into validated T15 data."""
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def draw(data=None):
    """Snapshot inclusion dot matrix alongside its effective update-weight staircase."""
    d = adapt_data(data)
    n = int(d["n_snapshots"])
    snapshots = np.arange(n)
    updates = np.arange(1, n)
    included = snapshots[None, :] >= updates[:, None]
    weights = included.mean(axis=1)
    edges = snapshots / float(n - 1)
    titles = d.get("titles") or [
        "(a) Which updates enter each checkpoint?",
        "(b) Row means give the effective weights",
    ]

    fig, axes = plt.subplots(1, 2, figsize=style.figsize(2.50), gridspec_kw=dict(wspace=0.24))
    a, b = axes
    style.no_grid(a)
    for spine in a.spines.values():
        spine.set_visible(False)
    a.set(xticks=[], yticks=[], xlim=(-1.60, n + 0.38), ylim=(n - 0.25, -0.60))
    a.set_title(titles[0])

    for j in snapshots:
        a.text(j, 0, rf"$\theta_{{{j}}}$", ha="center", va="center", color=style.INK)
    a.text(n, 0, d.get("share_header", "Share"), ha="center", va="center", color=style.BLUES[2], fontsize=7.5)
    for i, row in zip(updates, included):
        a.text(-1, i, rf"$u_{{{i}}}$", ha="center", va="center", color=style.INK)
        a.scatter(
            snapshots, [i] * n, s=46,
            facecolor=np.where(row, style.BLUE, "white"),
            edgecolor=np.where(row, "white", style.THEME["dark"]),
            lw=0.85,
        )
        a.text(n, i, f"{int(row.sum())}/{n}", fontsize=8.0, ha="center", va="center", color=style.BLUES[2])
    a.set_xlabel(d.get("xlabel_left", "Filled dots mark inherited updates"))

    b.stairs(weights, edges, baseline=None, color=style.BLUE, lw=1.9)
    b.plot([0, 1], [1, 0], color=style.RED, ls=style.DASH, lw=1.5)
    b.text(0.49, 0.85, f"{n} snapshots", color=style.BLUES[2], fontsize=7.7)
    if d.get("dense_label"):
        b.text(0.04, 0.13, d["dense_label"], color=style.REDS[2], fontsize=7.5, bbox=style.bb())
    b.set(
        xlim=(-0.03, 1.03), ylim=(-0.04, 1.05),
        yticks=[0, 0.5, 1], xticks=[0, 0.25, 0.5, 0.75, 1],
        xlabel=d.get("xlabel_right", "Fraction of window elapsed"),
        ylabel=d.get("ylabel_right", "Weight on update"),
        title=titles[1],
    )

    style.align_xlabels(fig, axes)
    stats = {
        "n_snapshots": n,
        "weights": [style.r_half(float(v), 4) for v in weights],
        "row_misalignment_pt": style.r_half(style.check_row(fig, axes), 2),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
