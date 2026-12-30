import numpy as np

from metamoo import FloatVar, Izui, Problem
from metamoo.algorithms.izui import coefficients


def test_support_and_optimal_cost():
    f = np.array([[1, 2], [2, 1], [3, 3]], float)
    w = coefficients(f, 2)
    assert min(f @ w) >= 1 - 1e-9
    np.testing.assert_allclose(w, [1 / 3, 1 / 3])


def test_negative_bounds_and_zero_objectives():
    m = Izui(2, 5, seed=4)
    m.solve(Problem(FloatVar([-4], [-2]), objectives=lambda x: (0, x[0])))
    assert m.nfe_counter == 25
    assert np.all(m.pop.get_solutions() <= -2)
