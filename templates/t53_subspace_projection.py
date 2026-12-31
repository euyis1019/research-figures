"""T53 · Atomic 3D oblique subspace projection schematic.
Single-concept template wrapping figkit.schematics.subspace_projection(): translucent oblique
subspace plane S, orthogonal normal axis S^perp, two state vectors sharing projection
Pi_S h_1 = Pi_S h_2, and curved dashed operator arrows T separating projections on S."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import io, schematics


DATA_SCHEMA = {
    "states": {
        "type": "matrix",
        "required": True,
        "shape": (2, 3),
        "desc": "Two 3D state vectors [h1, h2] sharing a nonzero projection onto S on opposite sides",
    },
    "transform": {
        "type": "matrix",
        "required": True,
        "shape": (3, 3),
        "desc": "3x3 linear operator matrix T acting on h1 and h2",
    },
    "normal": {
        "type": "list[float]",
        "required": False,
        "shape": (3,),
        "desc": "Nonzero 3D normal vector spanning S^perp (default [0, 0, 1])",
    },
    "plane_label": {"type": "str", "required": False, "desc": "Descriptive label for subspace plane S"},
    "plane_symbol": {"type": "str", "required": False, "desc": "Math symbol for subspace plane (default '$S$')"},
    "ortho_label": {"type": "str", "required": False, "desc": "Label for orthogonal normal axis"},
    "transform_label": {"type": "str", "required": False, "desc": "Operator symbol in equation annotations"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T53."""
    return {
        "states": [
            [1.0, 0.0, 1.2],
            [1.0, 0.0, -1.1],
        ],
        "transform": [
            [1.82, 0.0, 0.0],
            [0.04, 1.0, 0.62],
            [0.0, 0.0, 1.0],
        ],
        "normal": [0.0, 0.0, 1.0],
        "plane_label": "Candidate span",
        "plane_symbol": "$S$",
        "ortho_label": r"$n \in S^\perp$",
        "transform_label": "T",
        "title": "Subspace projection and orthogonal separation",
    }


def _normalize(d: dict) -> dict:
    states = np.asarray(d.get("states", []), dtype=float)
    transform = np.asarray(d.get("transform", []), dtype=float)
    normal = np.asarray(d.get("normal", [0.0, 0.0, 1.0]), dtype=float)
    if states.shape != (2, 3) or not np.isfinite(states).all():
        raise ValueError(f"states must be a finite 2x3 matrix, got shape {states.shape}")
    if transform.shape != (3, 3) or not np.isfinite(transform).all():
        raise ValueError(f"transform must be a finite 3x3 matrix, got shape {transform.shape}")
    if normal.shape != (3,) or not np.isfinite(normal).all() or float(np.linalg.norm(normal)) <= 0:
        raise ValueError("normal must be a finite nonzero 3-vector")

    n = normal / float(np.linalg.norm(normal))
    proj = states @ (np.eye(3) - np.outer(n, n))
    heights = states @ n
    tol = 1e-10 * float(np.linalg.norm(states))
    if float(np.linalg.norm(proj[0] - proj[1])) > tol or float(np.linalg.norm(proj[0])) <= tol:
        raise ValueError("states[0] and states[1] must share the same nonzero orthogonal projection onto S")
    if float(heights.min()) >= -tol or float(heights.max()) <= tol:
        raise ValueError("states must lie on opposite sides of the subspace plane S")

    d["states"] = states.tolist()
    d["transform"] = transform.tolist()
    d["normal"] = normal.tolist()
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ) into validated T53 data."""
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def draw(data=None):
    """3D oblique subspace projection schematic with orthogonal separation under T."""
    d = adapt_data(data)

    fig, ax = plt.subplots(figsize=(round(style.venue_width() * 0.72, 2), 3.15))
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.05, top=0.88)

    res = schematics.subspace_projection(
        ax,
        states=(d["states"][0], d["states"][1]),
        transform=d["transform"],
        normal=d["normal"],
        plane_label=d.get("plane_label", "Candidate span"),
        plane_symbol=d.get("plane_symbol", "$S$"),
        ortho_label=d.get("ortho_label", r"$n \in S^\perp$"),
        transform_label=d.get("transform_label", "T"),
        fontsize=8.2,
    )
    ax.set_title(d.get("title", "Subspace projection and orthogonal separation"), pad=6)

    stats = {
        "projected_distance": style.r_half(float(res["projected_distance"]), 3),
        "separated": bool(res["separated"]),
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
