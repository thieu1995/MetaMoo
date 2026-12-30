import numpy as np

from metamoo import LERD, FloatVar, Problem


def test_one_variable_budget():
    m = LERD(1, 8, partitions=2, samples=2, inner=1, warmup=1, seed=3)
    m.solve(Problem(FloatVar([-2], [3]), objectives=lambda x: (x[0] ** 2, (1 - x[0]) ** 2)))
    assert m.masks.shape == (2, 1) and m.nfe_counter == 16 + 12 + 16 + 32
    np.testing.assert_allclose(m.costs, m.pop.get_costs())
