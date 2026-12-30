import numpy as np

from metamoo import ConflictNSGA2
from metamoo.algorithms.conflictnsga2 import partition


def test_conflict_pairs_and_odd_width():
    x = np.arange(6)
    f = np.column_stack([x, x % 2, -x, -(x % 2), x * 0])
    groups = partition(f, 3)
    assert sorted(sorted(g) for g in groups) == [[0, 2], [1, 3], [4]]


def test_mating_stays_in_block(make_service_problem):
    m = ConflictNSGA2(4, 11, seed=23, cycles=1)
    m.solve(make_service_problem(services=4, queues=3))
    m.select(m.pop.agents, 2)
    assert len(m.blocks) == 2
    parents = m.mating()
    for group in m.blocks:
        assert np.isin(parents[:, group], group).all()
