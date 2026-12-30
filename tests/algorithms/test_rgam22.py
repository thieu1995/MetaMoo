import numpy as np

from metamoo import RGAM22


def test_normalize_then_sum():
    np.testing.assert_allclose(RGAM22.targets([[1, 100], [0, -100], [2, 100]]), [[1.5], [0], [2]])


def test_unconstrained_response():
    np.testing.assert_allclose(RGAM22.targets(np.empty((3, 0))), np.zeros((3, 1)))
