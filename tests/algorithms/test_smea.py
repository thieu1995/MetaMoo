import numpy as np

from metamoo import SMEA
from metamoo.utils.som import DecisionMap


def test_bijection():
    x = np.ones((11, 4))
    som = DecisionMap(x, 3, 4, 0.7)
    assert set(som.assign(x, np.random.default_rng(1), 1, 5)) == set(range(11))
    som.observe(x)
    assert len(som.samples) == 0


def test_non_square_population(make_service_problem):
    m = SMEA(2, 7, seed=3)
    m.solve(make_service_problem())
    assert len(m.pop.agents) == 7 and m.nfe_counter == 21
