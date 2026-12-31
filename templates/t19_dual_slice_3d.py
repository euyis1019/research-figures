"""T19 · A synthetic parameter subspace with two intersecting 3D loss slices.
All three axes are directions in parameter space; read loss from the shared colour bar on
both floor and wall slices. Paths and drop-guides are foreground overlays."""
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
    "x": {"type": "list[float]", "required": True, "desc": "1D ascending grid along decay direction x"},
    "y": {"type": "list[float]", "required": True, "desc": "1D ascending grid along transverse direction y"},
    "z": {"type": "list[float]", "required": True, "desc": "1D ascending grid along out-of-plane direction z"},
    "xy": {"type": "matrix", "required": True, "desc": "2D floor loss grid (len(y), len(x)) at z=0"},
    "yz": {"type": "matrix", "required": True, "desc": "2D wall loss grid (len(z), len(y)) at x=cut"},
    "cut": {"type": "float", "required": True, "desc": "x coordinate of the intersecting vertical wall"},
    "path": {"type": "matrix", "required": True, "desc": "3D optimization trajectory of shape (n_steps, 3)"},
    "tail": {"type": "matrix", "required": True, "desc": "3D tail checkpoints averaged into mean M, shape (n_tail, 3)"},
    "decay": {"type": "matrix", "required": True, "desc": "3D decay reference trajectory of shape (n_decay, 3)"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "zlabel": {"type": "str", "required": False, "desc": "Z-axis label"},
    "colorbar_label": {"type": "str", "required": False, "desc": "Shared colorbar label"},
    "legend_labels": {"type": "list[str]", "required": False, "shape": (3,), "desc": "Three legend labels [path, decay, endpoint->mean]"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T19."""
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
        "xlabel": r"Decay direction $x$",
        "ylabel": r"Transverse direction $y$",
        "zlabel": r"Out-of-plane direction $z$",
        "colorbar_label": "Toy loss (nats)",
        "legend_labels": ["Constant step", "Decay", r"Endpoint to mean $C \to M$"],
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
    if d.get("legend_labels") is not None and len(d["legend_labels"]) != 3:
        raise ValueError("legend_labels must contain 3 strings")
    d["x"] = x.tolist()
    d["y"] = y.tolist()
    d["z"] = z.tolist()
    d["xy"] = xy.tolist()
    d["yz"] = yz.tolist()
    d["cut"] = cut
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ) into validated T19 data."""
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def draw(data=None):
    """3D dual intersecting parameter-space loss slices with trajectories and drop guides."""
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
    leg_labs = d.get("legend_labels") or ["Constant step", "Decay", r"Endpoint to mean $C \to M$"]

    scale = landscape.loss_scale(xy, yz)
    fig = plt.figure(figsize=(min(style.venue_width(), 6.5), 4.8))
    ax = fig.add_axes([0.04, 0.05, 0.79, 0.92], projection="3d", computed_zorder=False)
    seam_err = landscape.dual_slices(ax, x, y, z, xy, yz, cut, scale, atol=1e-6)

    ax.plot(path[:, 0], path[:, 1], 0, ls=style.DOT, color=style.GRAY, lw=0.85, zorder=11)
    for a_v, b_v, c_v in tail:
        ax.plot([a_v, a_v], [b_v, b_v], [0, c_v], color=style.GRAY, ls=style.DOT, lw=0.65, zorder=11)
    ax.plot(*path.T, color=style.INK2, lw=1.35, zorder=12, label=leg_labs[0])
    ax.plot(*decay.T, color=style.RED, lw=1.8, zorder=13, label=leg_labs[1])
    ax.scatter(*tail[:-1].T, s=18, c=style.BLUES[0], edgecolors=style.BLUES[2],
               lw=0.6, depthshade=False, zorder=14)
    ax.plot(*np.stack((end, mean)).T, color=style.BLUE, ls=style.DASH, lw=1.6,
            zorder=15, label=leg_labs[2])

    def _anchor(p, label, color, shift, marker="o"):
        ax.scatter(*p, marker=marker, s=43, c=color, edgecolors="white", lw=1.0,
                   depthshade=False, zorder=16)
        ink = {style.BLUE: style.BLUES[2], style.RED: style.REDS[2]}.get(color, color)
        ax.text(*(p + np.asarray(shift, dtype=float)), label, color=ink,
                ha="center", va="center", fontsize=8.0, bbox=style.bb(), zorder=17)

    _anchor(origin, r"$O$", style.INK, [-0.14, 0.0, -0.02])
    _anchor(end, r"$C$", style.INK2, [-0.10, 0.02, 0.13])
    _anchor(mean, r"$M$", style.BLUE, [-0.17, 0.10, -0.04], "D")
    _anchor(target, r"$D$", style.RED, [-0.04, -0.13, -0.10])

    if x[0] <= 0.0 and x[-1] >= 1.2 and y[0] <= -0.4 and y[-1] >= 1.2 and z[0] <= -0.4 and z[-1] >= 0.8:
        ax.set_xticks([0, 0.4, 0.8, 1.2])
        ax.set_yticks([-0.4, 0, 0.4, 0.8, 1.2])
        ax.set_zticks([-0.4, 0, 0.4, 0.8])
    ax.set_xlabel(d.get("xlabel", r"Decay direction $x$"), labelpad=11)
    ax.set_ylabel(d.get("ylabel", r"Transverse direction $y$"), labelpad=11)
    ax.set_zlabel(d.get("zlabel", r"Out-of-plane direction $z$"), labelpad=3)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.02), fontsize=7.0)

    bar = fig.colorbar(scale, cax=fig.add_axes([0.825, 0.27, 0.022, 0.50]),
                       ticks=scale.norm.boundaries[::2])
    bar.set_label(d.get("colorbar_label", "Toy loss (nats)"))
    bar.ax.tick_params(labelsize=7.0)

    stats = {
        "seam_max_abs": float(seam_err),
        "loss_limits": [style.r_half(float(v), 4) for v in scale.get_clim()],
        "mean_xyz": [style.r_half(float(v), 4) for v in mean],
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
