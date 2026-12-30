import numpy as np

from metamoo import FloatVar, Problem
from metamoo.algorithms.hea import HEA, degree


def test_gain_loss():
    np.testing.assert_allclose(degree(np.array([[0, 2], [1, 0], [2, 3]])), [0.5, 2, -0.5])


def test_identical_objectives():
    m = HEA(2, 7, seed=0)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (1, 1, 1)))
    assert len({id(a) for a in m.pop.agents}) == 7
