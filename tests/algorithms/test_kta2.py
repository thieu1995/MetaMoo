import numpy as np

from metamoo.algorithms.kta2 import KTA2, RoutedKriging, favors_convergence
from metamoo.core.benchmark import get_zdt1_problem


def test_routing_and_test_direction():
    x = np.linspace(0, 1, 10)[:, None]
    f = np.hstack((x, 1 - x))
    m, s = RoutedKriging(x, f, 0.7).predict(x)
    assert np.all(s >= 0)
    np.testing.assert_allclose(m, f, atol=0.01)
    assert favors_convergence(f, f + 1)
    assert not favors_convergence(f + 1, f)


def test_infill_budget():
    m = KTA2(3, 10, batch=2, inner=2, seed=5)
    m.solve(get_zdt1_problem())
    assert 13 <= m.nfe_counter <= 16 and len(m.da) > 0


def test_zero_differences_do_not_force_a_small_sample_approximation():
    c = np.zeros((10, 2))
    d = c.copy()
    d[-6:, 0] = np.arange(1, 7)
    assert favors_convergence(c, d)
    assert not favors_convergence(c, c)
