import numpy as np

from metamoo import MOEGS, FloatVar, Problem
from metamoo.core.benchmark import get_dtlz2_problem


def test_flat_four_objective_response():
    m = MOEGS(2, 5, samples=4, seed=3)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (1, 1, 1, 1)))
    assert m.nfe_counter == 55
    assert np.isfinite(m.pop.get_solutions()).all()


def test_many_objective_archive():
    m = MOEGS(1, 7, samples=3, seed=9)
    m.solve(get_dtlz2_problem(n_objs=5))
    assert 0 < len(m.archive) <= 7
    assert len(m.best_front[0].objectives) == 5
