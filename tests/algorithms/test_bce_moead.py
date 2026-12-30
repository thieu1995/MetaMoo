import numpy as np

from metamoo import BCEMOEAD, Agent


def test_exploration_changes_at_most_one_incumbent(capacity_problem):
    m = BCEMOEAD(2, 8, max_replacements=3, seed=0)
    m.solve(capacity_problem)
    before = m.costs.copy()
    m.insert_explorer(Agent(np.zeros(30), np.array([-1.0, -1.0])))
    assert np.any(m.costs != before, axis=1).sum() == 1
    np.testing.assert_allclose(m.costs, m.pop.get_costs())
    assert 24 <= m.nfe_counter <= 40


def test_limited_and_global_replacement(capacity_problem):
    m = BCEMOEAD(1, 12, seed=0, delta=0, aggregation="pbi")
    m.solve(capacity_problem)
    assert len(m.mating_pool(0)) == 12
    assert m.max_replacements == 1
    assert all(not m.dominates(a, b) for a in m.archive for b in m.archive)
