import numpy as np

from metamoo import AGEMOEA
from metamoo.algorithms.age2 import geometry


def test_diagonal_sphere_and_scale():
    x = np.array([[0.0, 1.0], [1.0, 0.0], [2**-0.5, 2**-0.5], [0.99, 0.2]])
    p = geometry(x * [3, 4] + 10, AGEMOEA.estimate)[3]
    np.testing.assert_allclose(p, 2.0)
    assert AGEMOEA.estimate(x[:2], [0, 1]) == 1


def test_quasinorm():
    np.testing.assert_allclose(AGEMOEA.distances(np.eye(2), 0.5), [[0, 4], [4, 0]])
