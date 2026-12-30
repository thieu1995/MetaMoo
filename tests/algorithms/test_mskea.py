import numpy as np

from metamoo import MSKEA
from metamoo.core.benchmark import get_zdt1_problem


def test_cumulative_vote():
    s = MSKEA(3, 8)
    s.votes, s.seen = np.zeros(2), 0
    for group in [[[1, 0], [0, 1]], [[1, 1]], [[0, 1]]]:
        s.vote(np.array(group))
    np.testing.assert_allclose(s.votes, [0.5, 0.75])


def test_probe_budget_and_mask_consistency():
    s = MSKEA(8, 20, probes=1, seed=7)
    s.solve(get_zdt1_problem())
    assert s.nfe_counter == s.budget == 210
    np.testing.assert_allclose(s.pop.get_solutions(), s.mask * s.values)
