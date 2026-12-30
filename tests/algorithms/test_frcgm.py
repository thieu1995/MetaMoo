import numpy as np

from metamoo import FRCGM, FloatVar, Problem
from metamoo.algorithms._gradient import conjugate, jacobian


def test_jacobian_at_upper_bound_and_fixed_coordinate():
    p = Problem(FloatVar([0, 1], [1, 1]), objectives=lambda x: (x @ x, x.sum()), directions=("max", "min"))
    s = FRCGM(1, 4, seed=2)
    s.solve(p)
    a = s.make_agent(np.ones(2))
    n = s.nfe_counter
    np.testing.assert_allclose(jacobian(s, a), [[-2, 0], [1, 0]], atol=2e-6)
    assert s.nfe_counter == n + 1


def test_loss_of_descent_restarts():
    g = np.array([1.0, 0])
    np.testing.assert_equal(conjugate(g, g, 2 * g), -g)
    np.testing.assert_equal(conjugate(g, g, np.array([0.0, 1.0])), [-1, 1])
