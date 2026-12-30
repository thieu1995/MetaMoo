import numpy as np
import pytest

from metamoo import RNSGA2


def test_two_targets_and_dominance(capacity_problem):
    m = RNSGA2(2, 8, points=[[0, 1], [1, 0]], delta=0, seed=2)
    m.solve(capacity_problem)
    ranks, _ = m.ranking(np.array([[0, 1], [0.5, 0.5], [1, 0], [1, 1]]), 2)
    np.testing.assert_array_equal(ranks, [0, 1, 0, 2])
    assert not m.ranking(np.ones((4, 2)), 2)[0].any()


def test_zero_weights(capacity_problem):
    with pytest.raises(ValueError):
        RNSGA2(2, 6, weights=[0, 0]).solve(capacity_problem)
