import numpy as np

from metamoo import CMEGL, FloatVar, Problem
from metamoo.algorithms.cmegl import positive_mean


def test_limit_ignores_feasible():
    assert positive_mean(np.array([0, 2, 4])) == 3
    assert positive_mean(np.zeros(3)) == 0


def test_global_stop():
    m = CMEGL(4, 8, window=2, seed=4)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (0, 1)))
    assert m.stopped and m.nfe_counter == 24 + 24 + 16
