import numpy as np

from metamoo import NSGA2ARSBX
from metamoo.core.benchmark import get_dtlz2_problem


def test_even_pair_budget_and_basis():
    m = NSGA2ARSBX(3, 10, seed=6)
    m.solve(get_dtlz2_problem())
    assert m.nfe_counter == 40 and 0 < m.probability < 1
    np.testing.assert_allclose(m.basis.T @ m.basis, np.eye(m.problem.n_dims), atol=1e-12)


def test_rotated_pair_keeps_center():
    m = NSGA2ARSBX(2, 7, seed=5)
    m.basis = np.array([[1.0, 1.0], [-1.0, 1.0]]) / np.sqrt(2)
    a = np.eye(2)
    b = a + 3
    y = m.cross(a, b, np.array([True, False]))
    np.testing.assert_allclose(y[::2] + y[1::2], a + b)
