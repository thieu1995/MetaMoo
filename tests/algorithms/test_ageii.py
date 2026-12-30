import numpy as np

from metamoo import AGEII
from metamoo.algorithms.ageii import reduce_approximation


def test_additive_loss_preserves_endpoints():
    x = np.array([[0, 1], [0.5, 0.5], [1, 0]])
    np.testing.assert_array_equal(reduce_approximation(x, x[[0, 2]], 2), [0, 2])


def test_grid_units_and_exact_archive():
    f = np.array([[-0.01, 0.16], [-0.04, 0.13]])
    np.testing.assert_allclose(AGEII(1, 5, epsilon=0.1).grid(f), [[-0.1, 0.1]])
    assert len(AGEII(1, 5, epsilon=0).grid(f)) == 2
