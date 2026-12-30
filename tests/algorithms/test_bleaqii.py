import numpy as np

from metamoo import FloatVar, Problem
from metamoo.algorithms.bleaqii import BLEAQII, fit


def test_quadratic_map():
    x = np.random.default_rng(2).random((12, 2))
    model = fit(x, x[:, 0] * x[:, 1] + x[:, 1] ** 2)
    np.testing.assert_allclose(model([0.2, 0.3]), [0.15])


def test_both_levels_counted():
    p = Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (x[0] ** 2, x[1] ** 2))
    m = BLEAQII(4, 10, upper_dims=1, lower_steps=1, seed=7, tolerance=1.0)
    m.solve(p)
    assert m.upper_evaluations + m.lower_evaluations == m.nfe_counter
    assert m.mapping_counts["value"] + m.mapping_counts["response"] > 0
    assert m.mapping_counts["nested"] >= 10
