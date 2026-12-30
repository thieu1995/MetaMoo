import numpy as np

from metamoo.algorithms.cpsmoea import CPSMOEA, vote


def test_nearest_five():
    np.testing.assert_array_equal(vote([[0], [10]], np.arange(6)[:, None], 3), [True, False])


def test_preselection_budget(capacity_problem):
    m = CPSMOEA(3, 5, candidates=9, seed=1)
    m.solve(capacity_problem)
    assert m.nfe_counter == 20 and len(m.good) == len(m.bad) == 2
