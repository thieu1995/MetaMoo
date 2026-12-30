import numpy as np

from metamoo.algorithms.deagng import penalties
from metamoo.utils.gng import GrowingGas


def test_edges_and_growth():
    g = GrowingGas(np.eye(2), 2, 5)
    g.train(np.random.default_rng(0).random((40, 2)), 6, 80)
    assert len(g.nodes) == 6
    np.testing.assert_array_equal(g.age, g.age.T)
    assert (g.age.diagonal() < 0).all()


def test_isolated_and_duplicate():
    theta = penalties(np.ones((3, 2)), np.eye(3, dtype=bool), 0.3)
    assert np.isinf(theta).all()
