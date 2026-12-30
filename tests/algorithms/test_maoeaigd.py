import numpy as np

from metamoo import MaOEAIGD
from metamoo.algorithms.maoeaigd import assignment, proximity


def test_assignment_minimizes_total_and_signed_distances():
    cost = np.array([[1, 2], [2, 20], [4, 5]])
    np.testing.assert_equal(assignment(cost, [0, 1]), [1, 0])
    rank, d = proximity(np.array([[1, 1], [1, 3], [2, 3]]), np.array([[2, 2]]))
    np.testing.assert_equal(rank, [1, 2, 3])
    np.testing.assert_allclose(d[:, 0], [-np.sqrt(2), 1, 1])


def test_preliminary_evaluations_are_counted(make_service_problem):
    opt = MaOEAIGD(2, 9, seed=2, dnpe=3)
    opt.solve(make_service_problem())
    assert opt.nfe_counter == 9 * (2 + 3 * 3 + 2)
    assert opt.extremes.shape == (3, 3)
