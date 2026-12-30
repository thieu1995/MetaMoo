import numpy as np

from metamoo import FloatVar, Problem
from metamoo.algorithms.trimoeatar import TriMOEATAR, niches


def test_niche_layers():
    np.testing.assert_array_equal(niches(np.array([[0], [0.1], [0.9]]), np.array([1, 0, 2]), 0.2), [1, 0, 0])


def test_independent_coordinate():
    p = Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (x.sum(), 1 - x[0] + x[1]))
    m = TriMOEATAR(2, 8, probes=5, checks=1, seed=3)
    m.solve(p)
    np.testing.assert_array_equal(m.independent, [False, True])
    assert m.nfe_counter >= 8 * 4 + 10 + 3
