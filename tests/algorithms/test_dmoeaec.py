import numpy as np

from metamoo import DMOEAeC
from metamoo.algorithms.dmoeaec import assign, limits
from metamoo.core.benchmark import get_zdt1_problem


def test_box_assignment_handles_exact_fit():
    grid = limits(9, 2)
    assert assign(grid[4] - grid) == 4
    assert assign(2 - grid) == 8
    assert limits(9, 90).shape == (9, 90)


def test_odd_budget_and_degenerate_neighborhood():
    s = DMOEAeC(11, 7, seed=42)
    s.solve(get_zdt1_problem())
    assert s.nfe_counter == 84
    assert np.isfinite(s.utility).all()
