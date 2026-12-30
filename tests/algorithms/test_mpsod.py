import numpy as np

from metamoo import MPSOD, FloatVar, Problem
from metamoo.algorithms.mpsod import merit


def test_regional_merit():
    scores = merit(np.array([[0, 0], [1, 1], [1, 0], [2, 0]]), np.array([1.0, 0.0]))
    assert np.isinf(scores[0]) and scores[2] > scores[3] > scores[1]


def test_empty_regions_are_evaluated():
    m = MPSOD(2, 6, seed=3)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (1, 1)))
    assert m.nfe_counter == 12 + 5 + 2 * (6 + 5)
    assert len(m.pop.agents) == 6
    assert not m.velocities[1:].any()
