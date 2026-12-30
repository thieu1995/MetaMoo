import numpy as np

from metamoo import MOEADDRA
from metamoo.algorithms.moead_dra import updated_utility


def test_utilities_and_zero_denominator():
    actual = updated_utility(
        np.full(4, 0.6), np.array([0.0, 1.0, 1.0, 1.0]), np.array([0.0, 1.0, 0.9995, 0.98])
    )
    np.testing.assert_allclose(actual, [0.57, 0.57, 0.585, 1.0])


def test_extremes_and_budget(capacity_problem):
    model = MOEADDRA(3, 27, seed=0, utility_period=3)
    model.solve(capacity_problem)
    assert model.tick == 15
    np.testing.assert_array_equal(model.visits[[0, -1]], 15)
    assert model.visits.sum() == 75 and model.nfe_counter == 102
    assert (model.utility <= 1).all()
