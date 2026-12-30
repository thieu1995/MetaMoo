import numpy as np

from metamoo import SPEAR
from metamoo.algorithms.spear import layered_directions
from metamoo.utils.selection import region_rounds


def test_reference_count_and_simplex():
    for m, k, n in ((3, 1, 7), (3, 3, 28), (5, 2, 26)):
        refs = layered_directions(m, k)
        assert len(np.unique(refs, axis=0)) == n
        np.testing.assert_allclose(refs.sum(axis=1), 1)
        assert refs.min() >= 0


def test_strength_belongs_to_candidate():
    values = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])
    scores = SPEAR.fitness(values, np.array([2, 2, 2, 1]), np.zeros(4), 1.0)
    np.testing.assert_array_equal(scores, [0, 5, 8, 0])
    np.testing.assert_array_equal(region_rounds([1, 1, 2], [1, 2, 9], 2), [0, 2])
