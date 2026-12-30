import numpy as np

from metamoo import MSEA
from metamoo.algorithms.msea import diversity, stage
from metamoo.core.benchmark import get_zdt1_problem


def test_all_stages_and_two_neighbors():
    assert stage([[1], [2]], np.array([1, 1])) == 1
    assert stage([[1, 2]], np.array([1, 4])) == 2
    assert stage([[1, 2]], np.array([2, 4])) == 3
    assert diversity(np.array([np.inf, 5, 3, 7])) == 3.05


def test_count_sequential_trials():
    solver = MSEA(3, 7, seed=2)
    solver.solve(get_zdt1_problem())
    assert solver.stage_counts.sum() == 21
    assert solver.nfe_counter == 28
