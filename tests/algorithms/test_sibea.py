import numpy as np

from metamoo import SIBEA


def test_recompute_after_each_deletion():
    calls = []

    def indicator(x):
        calls.append(len(x))
        return x[:, 0].sum()

    opt = SIBEA(1, 2, indicator=indicator, seed=7)
    x = np.array([[0, 3], [1, 2], [2, 1], [3, 0]])
    np.testing.assert_array_equal(opt.select(x), [2, 3])
    assert calls == [4, 3, 3, 3, 3, 3, 2, 2, 2]


def test_dominator_count():
    opt = SIBEA(1, 2, seed=9)
    x = np.array([[2, 0], [0, 2], [2, 3], [3, 3]])
    np.testing.assert_array_equal(opt.select(x), [0, 1])
