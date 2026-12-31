"""T20 · The same synthetic grid as a 2D contour map and a 3D loss-height surface.
Lighting is disabled on the 3D surface so the colour scale has identical meaning across
both views; evaluated heights are plotted directly on the surface."""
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
    "x": {"type": "list[float]", "required": True, "desc": "1D ascending grid along direction x"},
    "y": {"type": "list[float]", "required": True, "desc": "1D ascending grid along direction y"},
    "xy": {"type": "matrix", "required": True, "desc": "2D loss height grid of shape (len(y), len(x))"},
    "scale_ref": {"type": "matrix", "required": False, "desc": "Optional extra 2D slice included when building colour scale"},
    "decay": {"type": "matrix", "required": True, "desc": "Trajectory points along the floor, shape (n_steps, 2 or 3)"},
    "decay_loss": {"type": "list[float]", "required": False, "desc": "Evaluated loss heights along decay (auto-interpolated if omitted)"},
    "mean": {"type": "list[float]", "required": True, "desc": "Mean point [x, y] or [x, y, z]"},
    "mean_loss": {"type": "float", "required": False, "desc": "Evaluated loss height at mean (auto-interpolated if omitted)"},
    "colorbar_label": {"type": "str", "required": False, "desc": "Colorbar and z-axis label"},
    "titles": {"type": "list[str]", "required": False, "shape": (2,), "desc": "Two panel titles [(a), (b)]"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T20."""
    return {
        "x": io.json_ready(_demo.x),
        "y": io.json_ready(_demo.y),
        "xy": io.json_ready(_demo.xy),
        "scale_ref": io.json_ready(_demo.yz),
        "decay": io.json_ready(_demo.decay),
        "decay_loss": io.json_ready(_demo.loss(*_demo.decay.T)),
        "mean": io.json_ready(_demo.mean),
        "mean_loss": float(_demo.loss(*_demo.mean)),
        "colorbar_label": "Toy loss (nats)",
        "titles": ["(a) Contours on the floor", "(b) Loss as height"],
    }


def _interp_grid(x: np.ndarray, y: np.ndarray, xy: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Bilinear interpolation on an ascending 2D grid (len(y), len(x))."""
    ix = np.clip(np.searchsorted(x, px) - 1, 0, x.size - 2)
    iy = np.clip(np.searchsorted(y, py) - 1, 0, y.size - 2)
    tx = np.clip((px - x[ix]) / np.maximum(x[ix + 1] - x[ix], 1e-12), 0.0, 1.0)
    ty = np.clip((py - y[iy]) / np.maximum(y[iy + 1] - y[iy], 1e-12), 0.0, 1.0)
    return (
        (1.0 - ty) * ((1.0 - tx) * xy[iy, ix] + tx * xy[iy, ix + 1])
        + ty * ((1.0 - tx) * xy[iy + 1, ix] + tx * xy[iy + 1, ix + 1])
    )


def _normalize(d: dict) -> dict:
    x = np.asarray(d.get("x", []), dtype=float)
    y = np.asarray(d.get("y", []), dtype=float)
    xy = np.asarray(d.get("xy", []), dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size < 2 or y.size < 2:
        raise ValueError("x and y must be 1D arrays with >= 2 points")
    if not (np.all(np.diff(x) > 0) and np.all(np.diff(y) > 0)):
        raise ValueError("x and y must be strictly ascending")
    if xy.shape != (y.size, x.size) or not np.isfinite(xy).all():
        raise ValueError(f"xy must be a finite ({y.size}, {x.size}) matrix")

    decay = np.asarray(d.get("decay", []), dtype=float)
    if decay.ndim != 2 or decay.shape[0] < 2 or decay.shape[1] not in (2, 3) or not np.isfinite(decay).all():
        raise ValueError("decay must be a finite (n>=2, 2 or 3) matrix")
    mean = np.asarray(d.get("mean", []), dtype=float)
    if mean.ndim != 1 or mean.size not in (2, 3) or not np.isfinite(mean).all():
        raise ValueError("mean must be a finite 2- or 3-element point")

    if d.get("decay_loss") is None:
        d["decay_loss"] = _interp_grid(x, y, xy, decay[:, 0], decay[:, 1]).tolist()
    else:
        dl = np.asarray(d["decay_loss"], dtype=float)
        if dl.shape != (decay.shape[0],) or not np.isfinite(dl).all():
            raise ValueError(f"decay_loss must have length {decay.shape[0]} with finite values")
        d["decay_loss"] = dl.tolist()

    if d.get("mean_loss") is None:
        d["mean_loss"] = float(_interp_grid(x, y, xy, np.array([mean[0]]), np.array([mean[1]]))[0])
    else:
        ml = float(d["mean_loss"])
        if not np.isfinite(ml):
            raise ValueError("mean_loss must be finite")
        d["mean_loss"] = ml

    if d.get("titles") is not None and len(d["titles"]) != 2:
        raise ValueError("titles must contain exactly 2 strings")
    d["x"] = x.tolist()
    d["y"] = y.tolist()
    d["xy"] = xy.tolist()
    d["decay"] = decay.tolist()
    d["mean"] = mean.tolist()
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ) into validated T20 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "xy" in raw or "decay" in raw:
            raw.setdefault("decay_loss", None)
        if "xy" in raw or "mean" in raw:
            raw.setdefault("mean_loss", None)
        if "xy" in raw and "scale_ref" not in raw:
            raw["scale_ref"] = None
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def draw(data=None):
    """2D floor contours paired with a flat-shaded 3D loss-height surface."""
    d = adapt_data(data)
    x = np.asarray(d["x"], dtype=float)
    y = np.asarray(d["y"], dtype=float)
    xy = np.asarray(d["xy"], dtype=float)
    decay = np.asarray(d["decay"], dtype=float)
    decay_loss = np.asarray(d["decay_loss"], dtype=float)
    mean = np.asarray(d["mean"], dtype=float)
    mean_loss = float(d["mean_loss"])
    cbar_label = d.get("colorbar_label", "Toy loss (nats)")
    titles = d.get("titles") or ["(a) Contours on the floor", "(b) Loss as height"]

    fields = [xy] if d.get("scale_ref") is None else [xy, np.asarray(d["scale_ref"], dtype=float)]
    scale = landscape.loss_scale(*fields)

    fig = plt.figure(figsize=style.figsize(3.10))
    grid = fig.add_gridspec(1, 2, left=0.08, right=0.94, bottom=0.19, top=0.92, wspace=0.47)
    top = fig.add_subplot(grid[0])
    side = fig.add_subplot(grid[1], projection="3d", computed_zorder=False)

    landscape.contour_map(top, x, y, xy, scale)
    top.set(xlabel=r"Direction $x$", ylabel=r"Direction $y$")
    if x[0] <= 0.0 and x[-1] >= 1.2:
        top.set_xticks([0, 0.4, 0.8, 1.2])
    bar = fig.colorbar(scale, cax=top.inset_axes([1.05, 0, 0.055, 1]), ticks=scale.norm.boundaries[::3])
    bar.set_label(cbar_label)
    bar.ax.tick_params(labelsize=7.0)

    landscape.camera(side, elev=31, azim=-54)
    side.set_box_aspect((1, 1, 0.62), zoom=1.06)
    xx, yy = np.meshgrid(x, y)
    cells = (xy[:-1, :-1] + xy[:-1, 1:] + xy[1:, :-1] + xy[1:, 1:]) / 4.0
    side.plot_surface(
        xx, yy, xy, facecolors=scale.to_rgba(cells), rstride=1, cstride=1,
        shade=False, linewidth=0, antialiased=False, zorder=1,
    )
    r_step = max(1, y.size // 8)
    c_step = max(1, x.size // 10)
    side.plot_wireframe(
        xx, yy, xy, rstride=r_step, cstride=c_step, color=style.INK2,
        alpha=0.45, lw=0.4, zorder=2,
    )
    side.set(xlim=(float(x[0]), float(x[-1])), ylim=(float(y[0]), float(y[-1])),
             zlim=scale.get_clim(), zticks=scale.norm.boundaries[::4])
    if x[0] <= 0.0 and x[-1] >= 1.2 and y[0] <= 0.0 and y[-1] >= 1.2:
        side.set_xticks([0, 0.6, 1.2])
        side.set_yticks([0, 0.6, 1.2])
    side.set_xlabel(r"$x$", labelpad=-1)
    side.set_ylabel(r"$y$", labelpad=-1)
    side.set_zlabel(cbar_label, labelpad=2)

    top.plot(decay[:, 0], decay[:, 1], color=style.RED, lw=1.6)
    side.plot(decay[:, 0], decay[:, 1], decay_loss, color=style.RED, lw=1.6, zorder=4)
    for px, py, pz, marker, color, label in [
        (mean[0], mean[1], mean_loss, "D", style.BLUE, "Mean"),
        (decay[-1, 0], decay[-1, 1], float(decay_loss[-1]), "o", style.RED, "Decay"),
    ]:
        top.plot(px, py, marker=marker, color=color, mec="white", mew=0.9, ms=6.0, ls="none", label=label)
        side.scatter(px, py, pz, marker=marker, color=color, edgecolor="white",
                     linewidth=0.9, s=34, depthshade=False, zorder=5)
    top.legend(loc="upper left", fontsize=7.0)
    top.set_title(titles[0])
    side.set_title(titles[1], pad=5)

    fig.canvas.draw()
    offset = max(
        abs(top.bbox.y0 - side.bbox.y0),
        abs(top.bbox.y1 - side.bbox.y1),
        abs(top.title.get_window_extent().y0 - side.title.get_window_extent().y0),
    )
    stats = {
        "box_and_title_misalignment_pt": style.r_half(float(offset * 72.0 / fig.dpi), 2),
        "grid_range": [style.r_half(float(xy.min()), 4), style.r_half(float(xy.max()), 4)],
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
