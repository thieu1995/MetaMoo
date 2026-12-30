import numpy as np

from metamoo.algorithms.bige import goals


def test_complementary_ties_and_flat_columns():
    g = goals(np.ones((2, 3)), 2, np.random.default_rng(2))
    np.testing.assert_allclose(g[:, 0], 0)
    np.testing.assert_allclose(np.sort(g[:, 1]), [0.5, 1.5])


def test_neighborhood_favors_proximity():
    x = np.array([[0, 0], [0.1, 0.1], [1, 1]])
    q = goals(x, 3, np.random.default_rng(4))
    np.testing.assert_allclose(q[1, 1], 3 * q[0, 1])
    assert q[2, 1] == 0
