"""Unit and QA tests for figkit.landscape across all 6 (style, theme) presets."""
from pathlib import Path
import sys
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import figkit
from figkit import landscape, qa, style


class SliceTests(unittest.TestCase):
    def setUp(self):
        # Different dimensions and a seam between samples on both axes.
        self.x = np.array([-1.0, 0.0, 1.0])
        self.y = np.array([-1.0, -0.5, 0.0, 1.0])
        self.z = np.array([-1.0, -0.6, -0.2, 0.3, 1.0])
        self.cut = 0.25
        self.xy = 5.0 + self.x[None, :] + self.y[:, None] ** 2
        self.yz = 5.0 + self.cut + self.y[None, :] ** 2 + 2.0 * self.z[:, None]
        style.apply("warm", style="classic")

    def tearDown(self):
        plt.close("all")
        style.apply("warm", style="classic")

    def check(self, xy, yz):
        return landscape.check_slices(self.x, self.y, self.z, xy, yz, self.cut, atol=1e-10)

    def test_interpolated_seam_and_colour_range(self):
        scale = landscape.loss_scale(self.xy, self.yz)
        lo, hi = scale.get_clim()
        self.assertLessEqual(lo, self.yz.min())
        self.assertGreaterEqual(hi, self.yz.max())
        ax = Figure().add_subplot(projection="3d")
        error = landscape.dual_slices(
            ax, self.x, self.y, self.z, self.xy, self.yz,
            self.cut, scale, atol=1e-10,
        )
        self.assertLess(error, 1e-10)
        self.assertEqual(ax.get_zlim(), (self.z[0], self.z[-1]))

    def test_misaligned_arrays_and_missing_values(self):
        for xy, yz in [
            (self.xy.T, self.yz),
            (self.xy, self.yz.T),
            (self.xy, self.yz + 0.01),
            (self.xy, self.yz[::-1]),
        ]:
            with self.assertRaises(ValueError):
                self.check(xy, yz)
        self.yz[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.check(self.xy, self.yz)
        with self.assertRaises(ValueError):
            landscape.loss_scale(self.xy, self.yz)

    def test_square_grid_with_wrong_orientation(self):
        self.x = self.y = self.z = np.array([-1.0, 0.0, 1.0])
        self.cut = 0.0
        xy = self.y[:, None] + 2.0 * self.x[None, :]
        yz = self.y[None, :] - self.z[:, None]
        self.assertEqual(self.check(xy, yz), 0.0)
        with self.assertRaises(ValueError):
            self.check(xy.T, yz)

    def test_no_extrapolation_or_repeated_coordinates(self):
        self.cut = 2.0
        with self.assertRaises(ValueError):
            self.check(self.xy, self.yz)
        self.cut = 0.25
        self.y[0] = self.y[1]
        with self.assertRaises(ValueError):
            self.check(self.xy, self.yz)

    def test_loss_scale_monotonic_luminance_across_all_six_presets(self):
        self.assertEqual(figkit.__version__, "0.8.0")
        for sym in ("landscape", "loss_scale", "check_slices", "contour_map", "camera", "dual_slices"):
            self.assertTrue(hasattr(figkit, sym), f"Missing figkit.{sym}")

        samples = np.linspace(0.0, 1.0, 12)
        for style_name in style.STYLES:
            for theme_name in ("warm", "cool", "white"):
                with self.subTest(style=style_name, theme=theme_name):
                    theme = style.apply(theme_name, style=style_name)
                    self.assertIn("landscape_stops", theme)
                    self.assertIn("valley_fill", theme)
                    scale = landscape.loss_scale(self.xy, self.yz, bands=12)
                    lums = [
                        qa._relative_luminance(np.asarray(to_rgb(scale.cmap(t)), dtype=float))
                        for t in samples
                    ]
                    for earlier, later in zip(lums, lums[1:]):
                        self.assertGreater(
                            earlier, later,
                            f"{style_name}/{theme_name} landscape luminance not strictly decreasing: {lums}",
                        )

    def test_dual_slices_3d_save_and_audit_no_clipping(self):
        x = np.linspace(-1.0, 1.0, 21)
        y = np.linspace(-1.0, 1.0, 21)
        z = np.linspace(-1.0, 1.0, 21)
        cut = 0.25
        xy = 5.0 + x[None, :] + y[:, None] ** 2
        yz = 5.0 + cut + y[None, :] ** 2 + 1.5 * z[:, None]

        with tempfile.TemporaryDirectory() as td:
            for style_name, theme_name in (("classic", "warm"), ("modern", "white")):
                with self.subTest(style=style_name, theme=theme_name):
                    style.apply(theme_name, style=style_name)
                    fig = plt.figure(figsize=(4.4, 3.6))
                    ax = fig.add_subplot(projection="3d")
                    scale = landscape.loss_scale(xy, yz)
                    landscape.dual_slices(ax, x, y, z, xy, yz, cut, scale, atol=1e-6)
                    ax.set_xlabel(r"direction $u$", labelpad=4)
                    ax.set_ylabel(r"direction $v$", labelpad=4)
                    ax.set_zlabel(r"direction $w$", labelpad=4)
                    rep = style.save(
                        fig, f"slices_{style_name}_{theme_name}", td,
                        svg=True, audit=True, check_wcag=True, strict=True, close=True,
                    )
                    self.assertTrue(rep["PASS"], rep)
                    self.assertEqual(rep["clipped_words"], 0)
                    self.assertEqual(rep["type3_fonts"], 0)
                    self.assertEqual(rep["raster_images"], 0)
                    self.assertEqual(rep["svg_outlined_text"], 0)
                    self.assertEqual(rep["wcag_violation_count"], 0)
                    for ext in ("png", "pdf", "svg"):
                        p = Path(td) / f"slices_{style_name}_{theme_name}.{ext}"
                        self.assertTrue(p.exists() and p.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
