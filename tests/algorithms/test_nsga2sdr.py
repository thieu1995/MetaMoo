import numpy as np

from metamoo import NSGA2SDR, FloatVar, Problem
from metamoo.algorithms.nsga2sdr import strengthened


def test_parallel_and_orthogonal():
    x = np.array([[1.0, 0], [1.1, 0], [0, 1.1], [0, 1.2]])
    relation = strengthened(x)
    assert relation[0, 1] and relation[2, 3] and not relation[0, 2]
    assert not relation.diagonal().any()


def test_constant_population():
    m = NSGA2SDR(3, 9, seed=2)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (0, 0, 0)))
    assert len(m.pop.agents) == 9 and not m.ranks.any()
