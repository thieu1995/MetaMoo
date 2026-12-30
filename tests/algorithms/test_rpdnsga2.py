import numpy as np

from metamoo import RPDNSGA2


def test_same_region_and_extremes():
    m = RPDNSGA2(2, 2)
    m.directions = np.eye(2)
    f = np.array([[0, 1], [1, 0], [0.2, 0.8], [0.3, 0.7], [1, 1]])
    rank, score = m.ranking(f, 1)
    np.testing.assert_array_equal(rank, [0, 0, 1, 2, 3])
    np.testing.assert_allclose(score, [0, 0, -0.2, -0.3, -1])


def test_tied_zero_vectors():
    m = RPDNSGA2(2, 3)
    m.directions = np.eye(3)
    r, d = m.ranking(np.ones((5, 3)), 2)
    assert not r.any() and not d.any()
