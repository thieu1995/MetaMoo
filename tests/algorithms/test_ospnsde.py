import numpy as np

from metamoo import FloatVar, Problem
from metamoo.algorithms.ospnsde import OSPNSDE, forecast


def test_projection_and_accounting():
    x = np.array([[1.0, 2.0], [2.0, 1.0]])
    np.testing.assert_allclose(forecast([x, x / 2, x / 4], 2), x / 16)
    calls = []

    def objectives(x):
        calls.append(1)
        return (x[0], 1 - x[0])

    task = Problem(FloatVar([0.0], [1.0]), objectives=objectives, n_objs=2)
    m = OSPNSDE(10, 8, steps=2, seed=8)
    m.solve(task)
    assert m.forecasts == 1 and m.lookahead == 25
    assert m.nfe_counter == len(calls)
