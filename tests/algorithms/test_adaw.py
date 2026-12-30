import numpy as np

from metamoo import AdaW
from metamoo.algorithms.adaw import better, trim_weights
from metamoo.core.benchmark import get_zdt1_problem


def test_objective_sum_tie_break():
    np.testing.assert_array_equal(
        better(np.array([1, 2]), np.array([[2, 2], [0, 2], [1, 2]]), np.ones(2), np.zeros(2)),
        [True, False, False],
    )


def test_most_shared_tie_break():
    costs = np.repeat([[0, 1], [1, 0]], 2, axis=0)
    w = np.array([[0.5, 0.5], [0.6, 0.4], [0.1, 0.9], [0.5, 0.5]])
    np.testing.assert_array_equal(trim_weights(costs, w, np.zeros(2), 3), [0, 1, 3])


def test_adaptation_size():
    model = AdaW(10, 20, n_neighbors=3, seed=10)
    model.solve(get_zdt1_problem())
    assert model.additions > 0 and len(model.external) <= 40
    assert model.weights.shape == (20, 2)
    np.testing.assert_allclose(model.pop.get_costs(), model.costs)
    model.external = model.external[:1]
    assert model.uncovered() == []
