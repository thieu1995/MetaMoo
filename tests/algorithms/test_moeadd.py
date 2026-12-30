import numpy as np

from metamoo import MOEADD
from metamoo.algorithms.moeadd import deletion
from metamoo.core.benchmark import get_dtlz2_problem


def test_isolated_worst_and_constraint():
    values = np.array([[0, 1], [1, 0], [2, 2]])
    scores = np.array([1.0, 2.0, 5.0])
    labels = np.array([0, 0, 1])
    assert deletion(values, labels, np.zeros(3), scores) == 1
    assert deletion(values, labels, np.array([1.0, 2.0, 5.0]), scores) == 1
    assert deletion(values, labels, np.array([0.0, 0.0, 5.0]), scores) == 2
    assert deletion(values, np.array([0, 1, 1]), np.zeros(3), scores) == 2


def test_tied_regions_and_duplicates():
    values = np.ones((4, 2))
    assert deletion(values, np.array([0, 0, 2, 2]), np.zeros(4), np.array([1, 1, 1, 2])) == 3
    opt = MOEADD(2, 12, seed=3)
    opt.solve(get_dtlz2_problem(n_objs=3))
    assert opt.nfe_counter == 36
    np.testing.assert_array_equal(opt.region, (opt.pop.get_costs() @ opt.directions.T).argmax(axis=1))
