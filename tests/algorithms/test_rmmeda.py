import numpy as np

from metamoo.algorithms.rmmeda import local_models


def test_line_without_residual():
    m, p = local_models(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]), 2, 1, np.random.default_rng(1))
    assert p[0] == 1 and m[0][-1] < 1e-12


def test_collapsed_models():
    _, p = local_models(np.zeros((5, 2)), 4, 3, np.random.default_rng(2))
    np.testing.assert_allclose(p, [1 / 3] * 3)
