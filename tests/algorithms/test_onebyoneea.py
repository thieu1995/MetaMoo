import numpy as np

from metamoo.algorithms.onebyoneea import sequential_selection


def test_reconsider_close_neighbors():
    x = np.array([[1.0, 0], [2, 0], [0, 1], [0, 2]])
    keep, ranks, z = sequential_selection(x, 3, 0.1)
    assert keep[:2] == [0, 2]
    np.testing.assert_array_equal(ranks, [1, 1, 2])
    assert z < 0.1


def test_zero_vectors_terminate():
    keep, rank, _ = sequential_selection(np.zeros((8, 3)), 4, 1.0)
    assert len(set(keep)) == 4 and rank[-1] == 4
