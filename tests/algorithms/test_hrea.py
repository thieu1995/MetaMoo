import numpy as np

from metamoo import HREA, FloatVar, Problem
from metamoo.algorithms.hrea import layers


def test_exclude_near_and_relax_remote():
    x = np.array([[0.0], [0.02], [1.0]])
    f = np.array([[1.0, 1], [1.01, 1.01], [1.2, 1.2]])
    assert layers(x, f, 0).tolist() == [0]
    assert layers(x, f, 0.3).tolist() == [0, 2]


def test_constant_front():
    m = HREA(4, 7, seed=2)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (1, 1)))
    assert len(m.hierarchy.agents) == 7
