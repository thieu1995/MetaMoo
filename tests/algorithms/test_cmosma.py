import numpy as np

from metamoo import CMOSMA


def test_separate_maps_and_budget(make_service_problem):
    m = CMOSMA(2, 9, seed=2)
    m.solve(make_service_problem(services=3, queues=4))
    a, b = m.maps
    assert not np.shares_memory(a.weights, b.weights)
    assert m.nfe_counter == 90 and len(m.helper.agents) == 9
