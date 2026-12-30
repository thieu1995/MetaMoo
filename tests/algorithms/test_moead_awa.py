import numpy as np
from scipy.spatial.distance import cdist

from metamoo import MOEADAWA
from metamoo.algorithms.moead_awa import fill_gaps, reciprocal_weights, sparse_subset
from metamoo.core.benchmark import get_dtlz2_problem


def test_gap_and_reciprocal_weights():
    np.testing.assert_allclose(reciprocal_weights([[1, 3], [0, 0]]), [[0.75, 0.25], [0.5, 0.5]])
    ends = np.array([[0, 1], [1, 0]])
    assert fill_gaps(ends, [[0, 1], [0.5, 0.5]], 1)[0] == 1
    assert len(np.unique(np.vstack((ends, ends))[sparse_subset(np.vstack((ends, ends)), 2)], axis=0)) == 2


def test_rebuild_neighbors():
    opt = MOEADAWA(4, 20, start=0.5, period=5, rate=0.2, seed=0, n_neighbors=5)
    opt.solve(get_dtlz2_problem(n_objs=3))
    assert opt.adjustments == 3 and 0 < len(opt.external) <= 30
    d = cdist(opt.weights, opt.weights)
    np.testing.assert_allclose(np.take_along_axis(d, opt.neighbors, axis=1), np.sort(d, axis=1)[:, :5])
    np.testing.assert_allclose(opt.costs, opt.pop.get_costs())
    np.testing.assert_allclose(opt.weights.sum(axis=1), 1)
