import numpy as np

from metamoo import IMMOEAD


def test_neighbourhood_and_cost_cache(capacity_problem):
    m = IMMOEAD(2, 14, groups=2, n_neighbors=3, seed=2)
    m.solve(capacity_problem)
    np.testing.assert_allclose(m.costs, m.pop.get_costs())
    assert m.neighbors.shape == (14, 3) and np.all(m.ideal <= m.costs.min(0))
