import numpy as np

from metamoo.algorithms.emyoc import representatives


def test_nearest_point_per_direction():
    f = np.array([[1, 0], [2, 0], [0, 3], [0, 1]], float)
    assert set(representatives(f, 2)) == {0, 3}


def test_zero_length_directions():
    assert len(set(representatives(np.zeros((5, 3)), 3))) == 3
