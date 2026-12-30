import numpy as np

from metamoo import MOEAPC
from metamoo.algorithms.moeapc import cell, grid
from metamoo.core.benchmark import get_dtlz2_problem


def test_polar_boundaries():
    assert cell(np.zeros(3), 5, 25) == 0
    assert cell(np.array([0.0, 1, 0]), 5, 25) == 20
    assert cell(np.array([0.0, 0, 1]), 5, 25) == 4
    assert grid(7, 50)[1].shape == (7, 49)


def test_partial_grid_keeps_budget():
    opt = MOEAPC(2, 7, seed=9)
    opt.solve(get_dtlz2_problem(n_objs=4))
    assert opt.nfe_counter == 21
    assert len(opt.pop.agents) == 7
