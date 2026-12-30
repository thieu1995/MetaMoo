import numpy as np

from metamoo import SMEA
from metamoo.core.benchmark import get_dtlz2_problem
from metamoo.utils.som import DecisionMap


def test_bijection():
    x = np.ones((11, 4))
    som = DecisionMap(x, 3, 4, 0.7)
    assert set(som.assign(x, np.random.default_rng(1), 1, 5)) == set(range(11))
    som.observe(x)
    assert len(som.samples) == 0


def test_non_square_population():
    m = SMEA(2, 7, seed=3)
    m.solve(get_dtlz2_problem(n_objs=3))
    assert len(m.pop.agents) == 7 and m.nfe_counter == 21
