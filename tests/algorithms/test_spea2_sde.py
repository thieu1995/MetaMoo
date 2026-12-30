import numpy as np

from metamoo import SPEA2SDE
from metamoo.utils.distance import shifted_distances


def test_orientation_and_density():
    x = np.array([[2, 0], [0, 1], [3, 4]])
    np.testing.assert_allclose(shifted_distances(x), [[0, 1, np.sqrt(17)], [2, 0, np.sqrt(18)], [0, 0, 0]])
    scores, distances = SPEA2SDE.fitness(x)
    np.testing.assert_allclose(scores, [1 / 3, 1 / 4, 2.5])
    assert np.isinf(distances.diagonal()).all()


def test_truncate_directed_distances():
    values = np.array([[0, 3], [1, 2.9], [4, 0]])
    scores, d = SPEA2SDE.fitness(values)
    assert SPEA2SDE.survivors(scores, d, 2) == [0, 2]
