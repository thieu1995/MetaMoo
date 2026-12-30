import numpy as np

from metamoo import FloatVar, Problem
from metamoo.algorithms.s3cmaes import S3CMAES, blocks


def test_noncontiguous_interactions():
    graph = np.zeros((4, 4), bool)
    graph[3, 0] = True
    groups = blocks(np.array([1, 2, 4, 5]), graph, 1)
    assert [list(g) for g in groups] == [[1, 5], [2], [4]]


def test_group_bounds_and_probes():
    p = Problem(FloatVar([-4] * 4, [-2] * 4), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    m = S3CMAES(2, 6, probes=4, batch=4, position_steps=2, seed=3)
    m.solve(p)
    assert m.nfe_counter > 4 * 4 and m.pop.get_solutions().max() <= -2
