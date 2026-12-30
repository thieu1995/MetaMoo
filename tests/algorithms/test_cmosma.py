import numpy as np

from metamoo import CMOSMA
from metamoo.core.benchmark import get_dtlz2_problem


def test_separate_maps_and_budget():
    m = CMOSMA(2, 9, seed=2)
    m.solve(get_dtlz2_problem(n_objs=4))
    a, b = m.maps
    assert not np.shares_memory(a.weights, b.weights)
    assert m.nfe_counter == 90 and len(m.helper.agents) == 9
