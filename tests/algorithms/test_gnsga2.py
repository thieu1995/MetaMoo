import numpy as np

from metamoo import GNSGA2, FloatVar, Problem


def test_preference_is_scale_independent():
    m = GNSGA2(1, 4)
    m.target = np.zeros(2)
    rank, _ = m.ranking(np.array([[2e15, 2e15], [1, -1], [-1, -1], [1, 1]]), 1)
    np.testing.assert_array_equal(rank, [2, 3, 0, 1])


def test_aspirations_in_user_units():
    m = GNSGA2(1, 6, seed=3, point=[2.0, 3.0])
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], x[0]), directions=["min", "max"]))
    np.testing.assert_equal(m.target, [2.0, -3.0])
