import numpy as np

from metamoo import FloatVar, Problem
from metamoo.algorithms.rveaigng import RVEAiGNG, extrapolate
from metamoo.utils.gng import GrowingGas


def test_boundary_and_isolated():
    graph = GrowingGas(np.array([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5]]), 3, 3)
    graph.age[0, 1] = graph.age[1, 0] = 0
    np.testing.assert_allclose(extrapolate(graph), [[1.2, 0], [0, 1.3], [0.5, 0.5]])


def test_single_direction():
    m = RVEAiGNG(2, 10, seed=7)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (0, 0, 0)))
    assert len(m.pop.agents) == 1 and m.nfe_counter == 30
