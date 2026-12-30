import numpy as np

from metamoo import CAMOEA
from metamoo.algorithms.camoea import references


def test_extremes_plus_centroid():
    x = np.array([[0.0, 1], [0.5, 0.5], [1, 0], [0.3, 0.7]])
    np.testing.assert_allclose(references(x, 3), [x.mean(0), x[0], x[2]])


def test_repeated_points_and_accepted_prefix():
    ids = CAMOEA(2, 6, seed=5).split(np.ones((10, 3)), 2, 4)
    assert min(ids) >= 2 and len(set(ids)) == 4
