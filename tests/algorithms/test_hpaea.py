import numpy as np

from metamoo.algorithms.hpaea import promising


def test_below_plane():
    for y in [0.4, 0.6]:
        x = np.array([[0, 1], [0.5, y], [1, 0]])
        np.testing.assert_array_equal(promising(x), [False, y < 0.5, False])


def test_rank_deficient():
    assert not promising(np.ones((8, 3))).any()
