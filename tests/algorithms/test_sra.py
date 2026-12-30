import numpy as np

from metamoo.algorithms.sra import indicators, stochastic_rank


def test_predecessors_and_stability():
    first, second = indicators(np.array([[100.0, 0], [0, 3], [0, 0]]))
    assert np.isfinite(first).all()
    np.testing.assert_allclose(second, [np.inf, 100, 3])


def test_pure_rank_endpoints():
    scores = np.array([[2, 3, 1], [1, 3, 2]])
    rng = np.random.default_rng(9)
    assert stochastic_rank(scores, 1, rng) == [1, 0, 2]
    assert stochastic_rank(scores, 0, rng) == [1, 2, 0]
