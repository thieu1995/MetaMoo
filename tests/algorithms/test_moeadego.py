import numpy as np

from metamoo import MOEADEGO
from metamoo.algorithms.moeadego import local_models, maximum_moments
from metamoo.core.benchmark import get_dtlz2_problem


def test_standard_normal_maximum():
    m, s = maximum_moments(np.zeros((1, 2)), np.ones((1, 2)))
    np.testing.assert_allclose(m, 1 / np.sqrt(np.pi))
    np.testing.assert_allclose(s**2, 1 - 1 / np.pi)
    m, s = maximum_moments(np.array([[1, 2, 4]]), np.zeros((1, 3)))
    assert m[0] == 4 and s[0] == 0


def test_models_use_nearest_points():
    x = np.array([[0.0], [1.0], [100.0], [101.0]])
    centers, models = local_models(x, x, 2, 2, np.random.default_rng(3))
    for center, model in zip(centers, models):
        assert abs(center[0] - model.offset[0]) < 1


def test_batch_budget():
    m = MOEADEGO(2, 8, batch=2, initial=10, inner=2, seed=1)
    m.solve(get_dtlz2_problem())
    assert 12 <= m.nfe_counter <= 14
