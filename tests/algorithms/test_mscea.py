import numpy as np

from metamoo.algorithms.mscea import boundary, density


def test_separate_limits():
    a = np.array([1, 4.0])
    assert np.all(boundary(a, 0.2, 5) > boundary(a, 0.8, 5))
    np.testing.assert_allclose(boundary(a, 1, 5), 0)


def test_constant_density():
    np.testing.assert_allclose(density(np.ones((7, 3))), 0.5)
