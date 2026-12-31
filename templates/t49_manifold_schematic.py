"""T49 · Atomic 2D dual-manifold KDE contour and trajectory schematic.
Single-concept template wrapping figkit.schematics.manifold_contour(): pure-NumPy 2D KDE
quantile contours, faint latent clouds, smooth aligned path vs. dashed prior shortcut, and
gold milestone marker."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figkit import io, schematics as sch


DATA_SCHEMA = {
    "clouds": {"type": "list", "required": True, "desc": "List of 2D point clouds (each shape N x 2)"},
    "cloud_labels": {"type": "list[str]", "required": True, "desc": "Manifold label per cloud"},
    "trajectory": {"type": "matrix", "required": True, "desc": "Aligned trajectory polyline (K x 2)"},
    "shortcut": {"type": "matrix", "required": False, "desc": "Optional dashed baseline shortcut polyline (K x 2)"},
    "milestones": {"type": "list", "required": False, "non_empty": False, "desc": "Milestone entries [x, y, label]"},
    "levels": {"type": "int", "required": False, "desc": "Number of KDE quantile contour rings"},
    "grid_n": {"type": "int", "required": False, "desc": "2D KDE evaluation grid resolution"},
    "legend_labels": {"type": "list[str]", "required": False, "desc": "Legend labels [trajectory, shortcut]"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Panel title"},
}


def default_data() -> dict:
    rng = np.random.default_rng(40)
    t_s = np.linspace(0.0, 1.0, 120)
    c_prior = np.column_stack([
        0.5 + 4.8 * t_s + rng.normal(0.0, 0.25, len(t_s)),
        0.85 + 0.22 * np.sin(2.5 * np.pi * t_s) + rng.normal(0.0, 0.20, len(t_s)),
    ])
    c_mm = np.column_stack([
        0.6 + 4.8 * t_s + rng.normal(0.0, 0.25, len(t_s)),
        3.05 + 0.20 * np.cos(2.0 * np.pi * t_s) + rng.normal(0.0, 0.20, len(t_s)),
    ])

    tt = np.linspace(0.0, 1.0, 32)
    smooth = 3 * tt**2 - 2 * tt**3
    traj = np.column_stack([
        0.75 + 4.35 * tt,
        0.90 + 2.15 * smooth,
    ])
    shortcut = np.column_stack([
        0.75 + 4.35 * tt,
        0.90 + 0.14 * np.sin(2.0 * np.pi * tt),
    ])
    return {
        "clouds": [io.json_ready(c_prior), io.json_ready(c_mm)],
        "cloud_labels": [
            r"Text-prior manifold $\mathcal{M}_{\mathrm{prior}}$",
            r"Grounded manifold $\mathcal{M}_{\mathrm{mm}}$",
        ],
        "trajectory": io.json_ready(traj),
        "shortcut": io.json_ready(shortcut),
        "milestones": [[float(traj[23, 0]), float(traj[23, 1]), "gate switch"]],
        "levels": 4,
        "grid_n": 60,
        "legend_labels": ["Ours (grounded path)", "Baseline (shortcut)"],
        "xlabel": "latent representation axis 1 (conceptual)",
        "title": "Cross-manifold alignment vs. prior shortcut",
    }


def _normalize(d: dict) -> dict:
    clouds = d["clouds"]
    if not isinstance(clouds, list) or len(clouds) == 0:
        raise ValueError("clouds must be a non-empty list of (N, 2) point arrays")
    if len(d["cloud_labels"]) != len(clouds):
        raise ValueError("cloud_labels length must match clouds length")
    for idx, cl in enumerate(clouds):
        arr = np.asarray(cl, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 5:
            raise ValueError(f"clouds[{idx}] must have shape (N>=5, 2), got {arr.shape}")
    traj = np.asarray(d["trajectory"], dtype=float)
    if traj.ndim != 2 or traj.shape[1] != 2 or traj.shape[0] < 2:
        raise ValueError(f"trajectory must have shape (K>=2, 2), got {traj.shape}")
    if d.get("shortcut") is not None:
        sc = np.asarray(d["shortcut"], dtype=float)
        if sc.ndim != 2 or sc.shape[1] != 2 or sc.shape[0] < 2:
            raise ValueError(f"shortcut must have shape (K>=2, 2), got {sc.shape}")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def draw(data=None):
    """2D dual-manifold KDE contour schematic comparing shortcut vs. grounded trajectory."""
    d = adapt_data(data)
    clouds = [np.asarray(c, dtype=float) for c in d["clouds"]]
    traj = np.asarray(d["trajectory"], dtype=float)
    shortcut = None if d.get("shortcut") is None else np.asarray(d["shortcut"], dtype=float)
    milestones = [
        (float(m[0]), float(m[1]), str(m[2])) for m in (d.get("milestones") or [])
    ]

    fig, ax = plt.subplots(figsize=style.figsize(2.85))
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.14, top=0.88)
    style.no_grid(ax, facecolor=style.THEME["face"])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_edgecolor(style.THEME["edge"])

    color_cycle = [style.RED, style.BLUE, style.TEAL, style.PURPLE]
    cols = [color_cycle[i % len(color_cycle)] for i in range(len(clouds))]

    res = sch.manifold_contour(
        ax,
        clouds,
        labels=d["cloud_labels"],
        colors=cols,
        trajectory=traj,
        shortcut=shortcut,
        milestones=milestones if milestones else None,
        levels=int(d.get("levels", 4)),
        grid_n=int(d.get("grid_n", 60)),
        fontsize=7.2,
    )
    ax.set_xlabel(d["xlabel"])
    ax.set_title(d["title"])

    leg_labs = d.get("legend_labels") or ["Ours (grounded path)", "Baseline (shortcut)"]
    handles = [Line2D([], [], color=style.BLUES[2], lw=1.9, ls="-", label=leg_labs[0])]
    if shortcut is not None and len(leg_labs) >= 2:
        handles.append(Line2D([], [], color=style.REDS[2], lw=1.4, ls=style.DASH_S, label=leg_labs[1]))
    ax.legend(handles=handles, loc="lower right", fontsize=6.9)

    stats = {"n_manifolds": res["n_clouds"], "n_steps": len(traj)}
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
