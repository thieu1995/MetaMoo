import numpy as np

from metamoo.algorithms.mosd import descent


def test_parallel_opposed_and_zero_gradients():
    np.testing.assert_allclose(descent(np.array([[1.0, 0], [2.0, 0]])), [-1, 0])
    np.testing.assert_allclose(descent(np.array([[1.0, 0], [-1.0, 0]])), [0, 0])
    np.testing.assert_allclose(descent(np.zeros((2, 2))), [0, 0])


def test_all_three_gradients_influence_step():
    np.testing.assert_allclose(descent(np.eye(3)), np.full(3, -1 / np.sqrt(3)))
