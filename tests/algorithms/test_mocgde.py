import numpy as np

from metamoo import MOCGDE, FloatVar, Problem
from metamoo.algorithms.mocgde import conflicts


def test_conflicting_variables():
    assert conflicts(np.array([[1, 0, -2], [-1, 2, 0]])).tolist() == [True, False, False]


def test_flat_response_restarts_and_counts_all_trials():
    m = MOCGDE(1, 8, search_size=3, seed=6)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (0, 0)))
    assert m.nfe_counter == 36
    assert m.memory == [(None, None, 0)] * 3 and len(m.archive) == 8
