import numpy as np

from metamoo import BinaryVar, Problem, SparseEA2
from metamoo.algorithms.sparseea2 import group_mutation, ordered_groups


def test_order_and_shared_mutation():
    x = np.array([[0.8, 0.2, 0.2, 0.9]])
    labels = ordered_groups(x, 2)
    np.testing.assert_array_equal(labels, [[1, 0, 0, 1]])
    y = group_mutation(x, np.zeros(4), np.ones(4), labels == 0, np.array([[0.9]]))
    assert y[0, 1] == y[0, 2] > 0.2
    np.testing.assert_allclose(x[labels == 1], y[labels == 1])


def test_binary_only_masks():
    m = SparseEA2(2, 9, seed=3)
    m.solve(Problem(BinaryVar(8), objectives=lambda x: (x.sum(), -x[0])))
    np.testing.assert_array_equal(m.mask, m.pop.get_solutions())
    assert m.nfe_counter == 8 + 27
