import numpy as np

from metamoo.algorithms.peea import fitness, margin


def test_margin_includes_all_dimensions():
    d = margin(np.array([[1.0, 0.0, 1.0], [2.0, 3.0, 2.0]]))
    np.testing.assert_allclose(d, [[0, 4], [4, 0]])


def test_axis_extremes_and_finite_density():
    score, extremes = fitness(np.array([[0, 1], [1, 0], [0.4, 0.4]]))
    assert set(extremes) == {0, 1}
    assert score[2] < min(score[:2])
    assert np.isfinite(fitness(np.ones((4, 3)))[0]).all()
