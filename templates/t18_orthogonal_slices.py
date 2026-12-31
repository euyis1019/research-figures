"""T18 · Two views of one synthetic loss field. The open circle marks the projected endpoint.
Orthogonal 2D contour slices (floor at z=0 and wall at x=cut) sharing one discrete loss
colour bar, with projected trajectory, tail checkpoints, and verified seam consistency."""
if __package__:
    from ._render import run_cli, style
    from . import _landscape_demo as _demo
else:
    from _render import run_cli, style
    import _landscape_demo as _demo

import numpy as np
import matplotlib.pyplot as plt
from figkit import io, landscape


DATA_SCHEMA = {
    "x": {"type": "list[float]", "required": True, "desc": "1D ascending grid coordinates along decay direction x"},
    "y": {"type": "list[float]", "required": True, "desc": "1D ascending grid coordinates along transverse direction y"},
    "z": {"type": "list[float]", "required": True, "desc": "1D ascending grid coordinates along out-of-plane direction z"},
    "xy": {"type": "matrix", "required": True, "desc": "2D floor loss grid of shape (len(y), len(x)) at z=0"},
    "yz": {"type": "matrix", "required": True, "desc": "2D wall loss grid of shape (len(z), len(y)) at x=cut"},
    "cut": {"type": "float", "required": True, "desc": "x coordinate of the vertical slice wall (must lie in x)"},
    "path": {"type": "matrix", "required": True, "desc": "3D optimization trajectory of shape (n_steps, 3)"},
    "tail": {"type": "matrix", "required": True, "desc": "3D tail checkpoints averaged into mean M, shape (n_tail, 3)"},
    "decay": {"type": "matrix", "required": True, "desc": "3D decay reference trajectory of shape (n_decay, 3)"},
    "titles": {"type": "list[str]", "required": False, "shape": (2,), "desc": "Optional two panel titles [(a), (b)]"},
    "colorbar_label": {"type": "str", "required": False, "desc": "Colorbar axis label"},
    "floor_note": {"type": "str", "required": False, "desc": "Corner caption in floor panel"},
    "wall_note": {"type": "str", "required": False, "desc": "Corner caption in wall panel"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T18."""
    return {
        "x": io.json_ready(_demo.x),
        "y": io.json_ready(_demo.y),
        "z": io.json_ready(_demo.z),
        "xy": io.json_ready(_demo.xy),
        "yz": io.json_ready(_demo.yz),
        "cut": float(_demo.cut),
        "path": io.json_ready(_demo.path),
        "tail": io.json_ready(_demo.tail),
        "decay": io.json_ready(_demo.decay),
        "titles": [r"(a) Floor at $z=0$", rf"(b) Wall at $x={_demo.cut:.1f}$"],
        "colorbar_label": "Toy loss (nats)",
        "floor_note": "Projected path",
        "wall_note": "Last six, projected",
    }


def _normalize(d: dict) -> dict:
    x = np.asarray(d.get("x", []), dtype=float)
    y = np.asarray(d.get("y", []), dtype=float)
    z = np.asarray(d.get("z", []), dtype=float)
    xy = np.asarray(d.get("xy", []), dtype=float)
    yz = np.asarray(d.get("yz", []), dtype=float)
    if x.ndim != 1 or y.ndim != 1 or z.ndim != 1 or min(x.size, y.size, z.size) < 2:
        raise ValueError("x, y, and z must be 1D coordinate arrays with >= 2 points")
    cut = float(d.get("cut", 0.0))
    landscape.check_slices(x, y, z, xy, yz, cut, atol=1e-6)

    for key in ("path", "tail", "decay"):
        arr = np.asarray(d.get(key, []), dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
            raise ValueError(f"{key} must be a finite (n>=2, 3) trajectory matrix")
        d[key] = arr.tolist()

    if d.get("titles") is not None and len(d["titles"]) != 2:
        raise ValueError("titles must contain exactly 2 strings")
    d["x"] = x.tolist()
    d["y"] = y.tolist()
    d["z"] = z.tolist()
    d["xy"] = xy.tolist()
    d["yz"] = yz.tolist()
    d["cut"] = cut
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ) into validated T18 data."""
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def draw(data=None):
    """Two orthogonal 2D loss contour slices sharing a unified colour scale and seam."""
    d = adapt_data(data)
    x = np.asarray(d["x"], dtype=float)
    y = np.asarray(d["y"], dtype=float)
    z = np.asarray(d["z"], dtype=float)
    xy = np.asarray(d["xy"], dtype=float)
    yz = np.asarray(d["yz"], dtype=float)
    cut = float(d["cut"])
    path = np.asarray(d["path"], dtype=float)
    tail = np.asarray(d["tail"], dtype=float)
    decay = np.asarray(d["decay"], dtype=float)
    origin, end, mean, target = path[0], path[-1], tail.mean(axis=0), decay[-1]
    titles = d.get("titles") or [r"(a) Floor at $z=0$", rf"(b) Wall at $x={cut:.1f}$"]

    seam_err = landscape.check_slices(x, y, z, xy, yz, cut, atol=1e-6)
    scale = landscape.loss_scale(xy, yz)

    fig, axes = plt.subplots(1, 2, figsize=style.figsize(3.10))
    fig.subplots_adjust(left=0.08, right=0.86, wspace=0.31)
    floor, wall = axes
    landscape.contour_map(floor, x, y, xy, scale)
    landscape.contour_map(wall, y, z, yz, scale)
    floor.axvline(cut, ls=style.DASH_S, color=style.GRAY, lw=0.85)
    wall.axhline(0.0, ls=style.DASH_S, color=style.GRAY, lw=0.85)

    def _point(ax, p, label, color, offset, marker="o", projected=False):
        ax.plot(*p, marker=marker, ls="none", ms=6.0, mfc="white" if projected else color,
                mec=color if projected else "white", mew=1.0, zorder=6)
        ink = {style.BLUE: style.BLUES[2], style.RED: style.REDS[2]}.get(color, color)
        ax.annotate(
            label, p, xytext=offset, textcoords="offset points",
            ha="right" if offset[0] < 0 else "left", va="center",
            color=ink, fontsize=8.0, bbox=style.bb(), zorder=7,
        )

    for ax, trace, coords in [(floor, path, slice(0, 2)), (wall, tail, slice(1, 3))]:
        ax.plot(*trace[:, coords].T, color=style.INK2, lw=1.2)
        ax.scatter(*tail[:-1, coords].T, s=15, facecolor=style.BLUES[0],
                   edgecolor=style.BLUES[2], lw=0.6, zorder=4)
        _point(ax, mean[coords], r"$M$", style.BLUE, (-8, 3), "D")

    floor.plot(*decay[:, :2].T, color=style.RED, lw=1.6)
    _point(floor, origin[:2], r"$O$", style.INK, (2, -11))
    _point(floor, target[:2], r"$D$", style.RED, (-9, -9))
    _point(floor, end[:2], r"$C_{\rm proj}$", style.INK2, (-9, 5), projected=True)
    floor.set(title=titles[0], xlabel=r"Decay direction $x$", ylabel=r"Transverse direction $y$")
    if d.get("floor_note"):
        floor.text(0.05, 0.92, d["floor_note"], transform=floor.transAxes,
                   color=style.INK, fontsize=7.2, bbox=style.bb())

    wall.plot(*np.stack((end, mean))[:, 1:].T, color=style.BLUE, lw=1.6, ls=style.DASH, zorder=5)
    _point(wall, end[1:], r"$C$", style.INK2, (-9, 2))
    wall.set(title=titles[1], xlabel=r"Transverse direction $y$", ylabel=r"Out-of-plane direction $z$")
    if d.get("wall_note"):
        wall.text(0.05, 0.92, d["wall_note"], transform=wall.transAxes,
                  color=style.INK, fontsize=7.2, bbox=style.bb())

    bar = fig.colorbar(scale, cax=wall.inset_axes([1.055, 0, 0.055, 1]), ticks=scale.norm.boundaries[::3])
    bar.set_label(d.get("colorbar_label", "Toy loss (nats)"))
    bar.ax.tick_params(labelsize=7.0)

    style.align_xlabels(fig, axes)
    stats = {
        "seam_max_abs": float(seam_err),
        "row_misalignment_pt": style.r_half(style.check_row(fig, axes), 2),
        "mean_xyz": [style.r_half(float(v), 4) for v in mean],
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
