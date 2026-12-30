import numpy as np

from metamoo.algorithms.pcsaea import comparison, merit


def test_reverse_votes_and_constant_columns():
    x = np.array([[0.0, 0.0], [1.0, 1.0], [0.1, 0.1]])
    score = comparison(x, np.array([1.0, 2.0, 1.0]), 0.1925)
    assert score(x[:1], x[1:2])[0] > 0.99
    np.testing.assert_allclose(score(x, x[::-1]), -score(x[::-1], x), atol=1e-12)
    assert np.isfinite(merit(np.ones((10, 3)), 0.9)).all()
