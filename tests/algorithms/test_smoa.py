import numpy as np

from metamoo import FloatVar, Problem
from metamoo.algorithms.smoa import SMOA, fill_gaps


def test_intermediate_gap():
    assert fill_gaps([[0], [4]], np.array([[1], [2], [3]]), 2) == [1, 0]


def test_batch_budget():
    m = SMOA(1, 6, designs=[[0], [1]], directions=9)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0])))
    assert len(m.pop.agents) == m.nfe_counter == 8
