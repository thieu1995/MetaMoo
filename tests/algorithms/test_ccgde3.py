import numpy as np

from metamoo import CCGDE3
from metamoo.core.benchmark import get_zdt1_problem


def test_separate_subpopulations_and_complete_partition():
    s = CCGDE3(2, 11, seed=31)
    s.solve(get_zdt1_problem())
    np.testing.assert_equal(np.sort(np.concatenate(s.blocks)), np.arange(30))
    assert s.nfe_counter == 54 and len(s.pop.agents) == 11
    assert all(len(group.agents) == 9 for group in s.groups)
    assert not set(s.groups[0].agents) & set(s.groups[1].agents)
