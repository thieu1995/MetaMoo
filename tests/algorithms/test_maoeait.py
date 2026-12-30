import numpy as np

from metamoo import MaOEAIT
from metamoo.algorithms.maoeait import subspace
from metamoo.core.benchmark import get_zdt1_problem


def test_principal_direction_is_not_a_variable_prefix():
    x = np.array([[0, 1, 1], [0, 2, 2], [0, 3, 3]])
    center, basis = subspace(x, 0.95)
    assert basis.shape == (1, 3)
    np.testing.assert_allclose(center + (x - center) @ basis.T @ basis, x, atol=1e-12)


def test_line_search_accounting():
    opt = MaOEAIT(2, 5, seed=3, line_steps=1)
    opt.solve(get_zdt1_problem())
    assert opt.nfe_counter == 5 * (3 + 7 * 2)
    assert len(opt.pop.agents) == 5
