import numpy as np

from metamoo.algorithms.knea import knees, weighted_distance


def test_knee_of_bent_front_and_singular_case():
    mask, d = knees(np.array([[0, 1], [0.2, 0.2], [1, 0]]), 1)
    assert mask.tolist() == [False, True, False]
    assert d[1] > 0
    assert knees(np.ones((6, 3)), 1)[0].sum() == 1


def test_weight_uses_deviation_from_mean():
    assert np.isclose(weighted_distance(np.array([[0], [1], [2], [3]]))[0], 2)
    np.testing.assert_equal(weighted_distance(np.zeros((2, 2))), [0, 0])
