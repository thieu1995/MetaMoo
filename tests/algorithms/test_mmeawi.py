import numpy as np

from metamoo import MMEAWI
from metamoo.algorithms.mmeawi import weighted_survivors
from metamoo.core.benchmark import get_zdt1_problem


def test_collapse_and_decision_crowding():
    x = np.array([[0.0, 0], [0, 0], [1, 0]])
    keep = weighted_survivors(x, np.ones((3, 2)), 2, 0.05, 0.5)
    assert 2 in keep and len(keep) == 2


def test_small_population_archive_limit():
    solver = MMEAWI(7, 4, seed=7)
    solver.solve(get_zdt1_problem())
    assert solver.nfe_counter == 11
    assert 0 < len(solver.archive) <= 4
