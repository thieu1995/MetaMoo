import numpy as np

from metamoo import MOCMA, FloatVar, Problem
from metamoo.algorithms.mocma import adapt_path


def test_high_success_damps_path():
    path, cov = adapt_path(
        np.zeros((2, 2)), np.tile(np.eye(2), (2, 1, 1)), np.ones((2, 2)), np.array([0.4, 0.5])
    )
    assert path[0, 0] > 0 and path[1, 0] == 0 and cov[0, 0, 1] > 0


def test_covariance_and_bounds():
    m = MOCMA(30, 10, sigma=0.8, seed=1)
    m.solve(Problem(FloatVar([0] * 3, [1] * 3), objectives=lambda x: (x @ x, (1 - x) @ (1 - x))))
    np.testing.assert_allclose(m.covariance, m.covariance.transpose(0, 2, 1))
    assert np.linalg.eigvalsh(m.covariance).min() > 0 and m.sigma.min() > 0
    assert np.all((m.pop.get_solutions() >= 0) & (m.pop.get_solutions() <= 1))
