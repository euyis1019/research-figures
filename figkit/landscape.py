"""Loss grids in row-major order. Pass xy[y, x] and yz[z, y] in one metric (v0.8)."""
from __future__ import annotations

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

if __package__:
    from . import style
else:
    import style


def loss_scale(*fields, bands: int = 12):
    """One light-to-dark scale for every view. Use after style.apply()."""
    if not fields or not 2 <= bands <= 256:
        raise ValueError("Choose 2 to 256 bands for one or more grids")
    lo = np.min([np.min(f) for f in fields])
    hi = np.max([np.max(f) for f in fields])
    if not np.isfinite([lo, hi]).all() or lo >= hi:
        raise ValueError("Loss grids need finite values and a nonzero joint range")
    # Round outwards to give the colour bar readable ticks without clipping data.
    unit = 10.0 ** np.floor(np.log10((hi - lo) / bands))
    start = np.floor(lo / unit) * unit
    step = np.ceil((hi - start) / (bands * unit)) * unit
    edges = start + step * np.arange(bands + 1)
    theme = style.THEME
    stops = theme.get(
        "landscape_stops",
        [theme["legend_face"], theme["face"], theme["dark"], style.GRAY],
    )
    cmap = LinearSegmentedColormap.from_list("loss", list(stops))
    return ScalarMappable(norm=BoundaryNorm(edges, cmap.N, clip=True), cmap=cmap)


def check_slices(x, y, z, xy, yz, cut, *, atol):
    """Check the intersection (cut, y, 0). Linear interpolation only inside the grid.

    When the seam is between samples, atol must include interpolation error.
    Check at least one independent anchor as well, especially on square grids.
    """
    for name, axis in zip("xyz", (x, y, z)):
        if (
            np.ndim(axis) != 1
            or len(axis) < 2
            or not np.isfinite(axis).all()
            or not np.all(np.diff(axis) > 0)
        ):
            raise ValueError(f"{name} must be finite and strictly increasing")
    if np.shape(xy) != (len(y), len(x)) or np.shape(yz) != (len(z), len(y)):
        raise ValueError("Expected floor [ny, nx] and wall [nz, ny]")
    if not (np.isfinite(xy).all() and np.isfinite(yz).all()):
        raise ValueError("Missing losses on a slice")
    if not (x[0] < cut < x[-1] and z[0] < 0 < z[-1]):
        raise ValueError("The seam must be inside both slices")
    a = [np.interp(cut, x, row) for row in xy]
    b = [np.interp(0, z, col) for col in np.asarray(yz).T]
    err = float(np.max(np.abs(np.subtract(a, b))))
    if not np.isfinite(atol) or not 0 <= err <= atol:
        raise ValueError(f"Seam error {err:.6g} exceeds tolerance {atol}")
    return err


def contour_map(ax, x, y, values, scale):
    """Draw an equal-unit quantitative map with a shared scale."""
    style.no_grid(ax)
    edges = scale.norm.boundaries
    ax.contourf(x, y, values, levels=edges, cmap=scale.cmap, norm=scale.norm)
    ax.contour(
        x, y, values, levels=edges[2:-1:2], colors=style.INK2,
        linewidths=0.55, alpha=0.58,
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))


def camera(ax, *, elev: float = 29, azim: float = -138):
    """Muted panes and an orthographic camera for static, comparable views."""
    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)
    ax.set_facecolor("white")
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
        axis.set_pane_color((1, 1, 1, 0))
        axis.line.set_color(style.GRAY)
        axis.line.set_linewidth(0.7)
    ax.tick_params(labelsize=7, pad=0)


def _split(axis, rows, at):
    """Split each row at an existing grid line or insert the interpolated line."""
    i = np.searchsorted(axis, at)
    if axis[i] != at:
        column = [np.interp(at, axis, row) for row in rows]
        axis = np.insert(axis, i, at)
        rows = np.insert(rows, i, column, axis=1)
    return (axis[:i + 1], rows[:, :i + 1]), (axis[i:], rows[:, i:])


def dual_slices(ax, x, y, z, xy, yz, cut, scale, *, atol):
    """Floor at z=0 and wall at x=cut. Returns maximum absolute seam error.

    Static view from negative x, negative y, positive z with manual depth order.
    Draw paths and labels at zorder >= 12.
    """
    err = check_slices(x, y, z, xy, yz, cut, atol=atol)
    x, y, z, xy, yz = (np.asarray(v, dtype=float) for v in (x, y, z, xy, yz))
    camera(ax)
    ax.computed_zorder = False
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), zlim=(z[0], z[-1]))
    ax.set_box_aspect((np.ptp(x), np.ptp(y), np.ptp(z)))
    near, far = _split(x, xy, cut)
    lower, upper = _split(z, yz.T, 0)
    edges = scale.norm.boundaries

    def plane(part, wall, layer):
        coord, grid = part
        u, v = np.meshgrid(coord, y)
        # mplot3d puts the scalar field in the slot of the fixed coordinate.
        args = (grid, v, u) if wall else (u, v, grid)
        plane_args = dict(zdir="x", offset=cut) if wall else dict(zdir="z", offset=0)
        ax.contourf(
            *args, **plane_args, levels=edges, cmap=scale.cmap,
            norm=scale.norm, zorder=layer,
        )
        ax.contour(
            *args, **plane_args, levels=edges[2:-1:2], colors=style.INK2,
            linewidths=0.5, alpha=0.58, zorder=layer + 0.2,
        )
        # Draw the outer edges in the same depth order as their own half-plane.
        lo, hi = coord[0], coord[-1]
        a = [lo, hi, hi, lo, lo]
        b = [y[0], y[0], y[-1], y[-1], y[0]]
        frame = ([cut] * 5, b, a) if wall else (a, b, [0] * 5)
        ax.plot(*frame, color=style.INK, lw=0.75, zorder=layer + 0.4)

    # Two intersecting polygons cannot be sorted by a single depth per plane.
    plane(far, False, 1)
    plane(lower, True, 3)
    plane(near, False, 5)
    plane(upper, True, 7)
    seam = ([cut, cut], [y[0], y[-1]], [0, 0])
    ax.plot(*seam, color="white", lw=2.2, zorder=9)
    ax.plot(*seam, color=style.INK2, lw=0.95, ls=style.DASH_S, zorder=10)
    return err


__all__ = [
    "loss_scale",
    "check_slices",
    "contour_map",
    "camera",
    "dual_slices",
]
