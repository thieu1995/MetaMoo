import numpy as np

from metamoo import PBRVEA
from metamoo.algorithms.pbrvea import indicator_front
from metamoo.core.benchmark import get_dtlz2_problem


def test_competing_indicators():
    x = np.array([[0.1, 0], [0.5, 0], [0.9, 0]])
    assert indicator_front(x, np.array([[0, 0], [1, 0]])) == [0, 1]


def test_all_observations_used_for_training():
    model = PBRVEA(3, 12, inner=3, seed=19)
    model.solve(get_dtlz2_problem(n_objs=3, k=2))
    assert 15 <= model.nfe_counter == len(model.fit().x) == len(model.evaluated)
    assert len(model.pop.agents) == 12
