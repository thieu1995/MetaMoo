import numpy as np

from metamoo import FloatVar, Problem
from metamoo.algorithms.immoea import IMMOEA, posterior


def test_linear_posterior():
    x = np.array([1.0, 2.0, 3.0])
    query = np.array([0.0, 1.5])
    mean, std = posterior(x, 2 * x[:, None], query)
    gram = np.outer(x, x) + 1e-4 * np.eye(3)
    np.testing.assert_allclose(mean[:, 0], np.outer(query, x) @ np.linalg.solve(gram, 2 * x))
    assert std[1] > std[0] == 0.01


def test_small_dimension():
    p = Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0]))
    m = IMMOEA(2, 11, groups=2, seed=3)
    m.solve(p)
    assert 0 < len(m.pop.agents) <= 11
