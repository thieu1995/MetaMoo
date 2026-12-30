import numpy as np

from metamoo.algorithms.mcead import MCEAD, nominations


def test_distinct_nominations_and_screening_cost(capacity_problem):
    f = np.array([[0, 0], [1, 1], [2, 2]])
    assert nominations(f, np.zeros(2), np.eye(2)).tolist() == [True, True, False]
    m = MCEAD(2, 8, inner=5, seed=12)
    m.solve(capacity_problem)
    assert m.nfe_counter == len(m.evaluated) == 24
    np.testing.assert_allclose(m.ideal, np.min([a.costs for a in m.evaluated], axis=0))
