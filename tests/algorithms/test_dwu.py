import numpy as np

from metamoo.algorithms.dwu import spread_pair, weighted_distances


def test_dominated_pair():
    d = weighted_distances(np.array([[0], [4], [6]]), [[0, 1], [1, 0], [2, 2]])
    np.testing.assert_allclose(d[0], [0, 4, 2])


def test_flat_distances_and_two_seeds():
    assert len(set(spread_pair(np.zeros((6, 6)), [1, 4], 4))) == 4
