"""Run with python3 -m unittest discover -s tests."""
import unittest

import numpy as np
from matplotlib.figure import Figure

from figkit import landscape


class SliceTests(unittest.TestCase):
    def setUp(self):
        # Different dimensions and a seam between samples on both axes.
        self.x = np.array([-1., 0., 1.])
        self.y = np.array([-1., -0.5, 0., 1.])
        self.z = np.array([-1., -0.6, -0.2, 0.3, 1.])
        self.cut = 0.25
        self.xy = 5 + self.x[None, :] + self.y[:, None]**2
        self.yz = 5 + self.cut + self.y[None, :]**2 + 2*self.z[:, None]

    def check(self, xy, yz):
        return landscape.check_slices(self.x, self.y, self.z, xy, yz, self.cut, atol=1e-10)

    def test_interpolated_seam_and_colour_range(self):
        scale = landscape.loss_scale(self.xy, self.yz)
        lo, hi = scale.get_clim()
        self.assertLessEqual(lo, self.yz.min())
        self.assertGreaterEqual(hi, self.yz.max())
        ax = Figure().add_subplot(projection="3d")
        error = landscape.dual_slices(ax, self.x, self.y, self.z, self.xy, self.yz,
                                      self.cut, scale, atol=1e-10)
        self.assertLess(error, 1e-10)
        self.assertEqual(ax.get_zlim(), (self.z[0], self.z[-1]))

    def test_misaligned_arrays_and_missing_values(self):
        for xy, yz in [(self.xy.T, self.yz), (self.xy, self.yz.T),
                       (self.xy, self.yz + 0.01), (self.xy, self.yz[::-1])]:
            with self.assertRaises(ValueError):
                self.check(xy, yz)
        self.yz[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.check(self.xy, self.yz)
        with self.assertRaises(ValueError):
            landscape.loss_scale(self.xy, self.yz)

    def test_square_grid_with_wrong_orientation(self):
        self.x = self.y = self.z = np.array([-1., 0., 1.])
        self.cut = 0.
        xy = self.y[:, None] + 2*self.x[None, :]
        yz = self.y[None, :] - self.z[:, None]
        self.assertEqual(self.check(xy, yz), 0.)
        with self.assertRaises(ValueError):
            self.check(xy.T, yz)

    def test_no_extrapolation_or_repeated_coordinates(self):
        self.cut = 2.
        with self.assertRaises(ValueError):
            self.check(self.xy, self.yz)
        self.cut = 0.25
        self.y[0] = self.y[1]
        with self.assertRaises(ValueError):
            self.check(self.xy, self.yz)
