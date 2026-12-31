"""Synthetic coordinates shared by T18–T20. Distances use the same units on all axes."""
import numpy as np

# Three grids with different lengths help catch accidental transposes.
x = np.linspace(-0.2, 1.4, 81)
y = np.linspace(-0.4, 1.2, 65)
z = np.linspace(-0.6, 1.0, 97)
cut = x[55]


def loss(a, b, c):
    cross = b - 0.13 * np.sin(np.pi * (a - 1.16))
    return (1.6 + 0.13 * (a - 1.16)**2 + 0.10 * cross**2
            + 0.25 * np.minimum(cross, 0)**2 + 0.30 * c**2)


xy = loss(x[None, :], y[:, None], 0)
yz = loss(cut, y[None, :], z[:, None])
tail = np.array([[0.61, 0.25, -0.32], [0.85, 0.38, -0.53], [0.90, 0.51, -0.24],
                 [1.00, 0.69, -0.19], [1.14, 0.84, 0.48], [0.90, 0.93, 0.80]])
path = np.vstack(([[0, 0, 0], [0.22, 0.04, 0.03], [0.42, 0.10, -0.06],
                   [0.51, 0.13, -0.10], [0.56, 0.18, -0.13]], tail))
t = np.linspace(0, 1, 31)
decay = np.column_stack((1.16 * t, -0.08 * np.sin(np.pi * t), 0 * t))
origin, end, mean, target = path[0], path[-1], tail.mean(axis=0), decay[-1]
np.testing.assert_allclose(mean, [cut, 0.60, 0], atol=1e-12)
np.testing.assert_allclose(xy[16, 68], loss(*target), atol=1e-12)
