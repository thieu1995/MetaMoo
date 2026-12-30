import numpy as np

from metamoo.algorithms.prea import indicator, region


def test_dominated_sign_and_equal_rows():
    x = np.array([[1, 1], [1, 2], [2, 1], [1, 1]], float)
    d = indicator(x)
    assert d[1, 0] == -1 and d[0, 1] == 1
    assert d[3, 0] == 0
    assert set(region(x, d, 2)) == {0, 3}


def test_region_keeps_unique_indices():
    x = np.array([[i, 12 - i] for i in range(1, 12)], float)
    assert len(set(region(x, indicator(x), 5))) == 5
