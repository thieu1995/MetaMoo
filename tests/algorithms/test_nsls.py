import numpy as np

from metamoo import NSLS, FloatVar, Problem
from metamoo.algorithms.nsls import farthest


def test_farthest_preserves_ends_and_middle():
    f = np.array([[i, 4 - i] for i in range(5)])
    assert set(farthest(f, 3, np.random.default_rng(1))) == {0, 2, 4}


def test_two_evaluations_per_coordinate():
    m = NSLS(3, 7, seed=0)
    m.solve(Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (x.sum(), -x.sum())))
    assert m.nfe_counter == 7 + 7 * 3 * 4
