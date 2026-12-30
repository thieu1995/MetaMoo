import numpy as np

from metamoo.algorithms.emmoea import associate, indicator


def test_indicator():
    np.testing.assert_allclose(indicator([[0, 1], [1, 0]]), [1 - 2**0.5] * 2)
    np.testing.assert_allclose(indicator(np.ones((4, 3))), 0)


def test_one_per_region():
    assert set(associate([[1, 0], [2, 0], [0, 1]], np.eye(2))) == {0, 2}
