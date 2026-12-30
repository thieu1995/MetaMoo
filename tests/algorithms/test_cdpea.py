import numpy as np

from metamoo import CDPEA
from metamoo.algorithms.cdpea import regional_penalty
from metamoo.core.benchmark import get_zdt1_problem


def test_regional_worst_is_local():
    x = np.array([[1.0, 4], [5, 0], [7, 8]])
    out = regional_penalty(x, np.array([0.5, 1, 0]), np.array([0, 0, 1]), 1)
    np.testing.assert_equal(out, [[3, 4], [5, 4], [7, 8]])


def test_shared_evaluations():
    solver = CDPEA(3, 9, seed=5)
    solver.solve(get_zdt1_problem())
    assert solver.nfe_counter == 36 and len(solver.auxiliary.agents) == 9
    assert 0 <= solver.gamma <= 1
