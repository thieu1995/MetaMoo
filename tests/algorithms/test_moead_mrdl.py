import numpy as np

from metamoo import MOEADMRDL
from metamoo.algorithms.moead_mrdl import forecast, relative_loss
from metamoo.core.benchmark import get_zdt1_problem


def test_projection_ratios():
    old = np.array([[1, 4], [2, 0]])
    np.testing.assert_allclose(relative_loss(old, np.array([1, 2]), [[1, 0]]), [2, 0])
    np.testing.assert_allclose(relative_loss(old, np.zeros(2), [[1, 0]]), [np.inf, 1])


def test_operator_adaptation():
    np.testing.assert_allclose(forecast([1, 2, 4], 1), 8)
    opt = MOEADMRDL(3, 20, seed=5)
    opt.solve(get_zdt1_problem())
    opt.losses = []
    opt.adapt(None)
    assert opt.losses == []
    opt.adapt(1)
    eta = opt.eta_c
    opt.adapt(2)
    assert opt.noise == 0.5 and opt.eta_c == max(2, eta - 2)
    opt.adapt(0)
    assert opt.noise == 0
