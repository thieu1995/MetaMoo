import numpy as np

from metamoo.algorithms.icma import indicator, zones


def test_ratio_orientation():
    x = np.array([[1, 1], [2, 3], [1, 4]])
    d = indicator(x, np.array([0, 0, 1]))
    assert np.isclose(d[1, 0], -np.log(3)) and d[0, 2] > 0
    assert np.isinf(d.diagonal()).all()


def test_repeated_points():
    x = np.ones((9, 2))
    ids = zones(x, indicator(x, np.zeros(9)), np.eye(2))
    assert len(set(ids)) == 2
