import numpy as np

from metamoo import TiGE2
from metamoo.algorithms.tige2 import violation
from metamoo.core.benchmark import get_zdt1_problem


def test_violation_scaling_and_satisfied_constraints():
    g = np.array([[2, -1, 0], [1, 0, 3], [-1, 0, 1]])
    np.testing.assert_allclose(violation(g), [1 / 3, 0.5, 1 / 9])
    np.testing.assert_equal(violation(np.empty((2, 0))), [0, 0])


def test_penalty_reset_and_unconstrained():
    solver = TiGE2(2, 7, epsilon=0.1, growth=2, seed=42)
    for _ in range(2):
        solver.solve(get_zdt1_problem())
        assert solver.penalty == 0.4
        assert not solver.values[:, 1].any()
