import numpy as np

from metamoo import SCDAS
from metamoo.algorithms.scdas import votes


def test_equivalence_to_angular_projection():
    f = np.array([[1, 2, 4], [3, 1, 2], [4, 3, 1], [2, 2, 2]])
    x = f - f.min(axis=0)
    r = np.linalg.norm(x, axis=1, keepdims=True)
    angle = np.arccos(x / r)
    axes = np.diag(x.max(axis=0) + 0.01)
    count = np.zeros(len(x))
    for i, row in enumerate(x):
        phi = np.arcsin(r[i] * np.sin(angle[i]) / np.linalg.norm(axes - row, axis=1))
        shifted = r * np.sin(angle + phi) / np.sin(phi)
        count += np.all(shifted > shifted[i], axis=1)
    np.testing.assert_array_equal(votes(f), count)


def test_constant_axes_and_original_front_order():
    rank, _ = SCDAS(1, 4).ranking(np.array([[1, 1], [1, 1], [2, 1]]), 1)
    np.testing.assert_array_equal(rank, [0, 0, 1])
