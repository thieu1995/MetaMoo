import numpy as np

from metamoo import SMSEGO
from metamoo.algorithms.smsego import s_metric
from metamoo.utils.volume import hypervolume, improvement, reference_margin


def test_extreme_point_subtracts_overlap():
    f = np.array([[1.0, 3.0], [2.0, 2.0]])
    ref = np.array([4.0, 4.0])
    assert hypervolume(f, ref) == 5
    assert improvement(np.array([0.0, 3.0]), f, ref) == 1
    assert s_metric(np.array([3.0, 3.0]), f, ref, 0) < 0
    assert (reference_margin(-f) > -f.min(axis=0)).all()


def test_expensive_budget_and_3d(make_service_problem):
    opt = SMSEGO(2, 10, initial=10, inner=3, seed=9)
    opt.solve(make_service_problem(queues=2))
    assert opt.nfe_counter == 12
    assert hypervolume(np.array([[0, 0, 1], [0, 1, 0]]), np.array([2, 2, 2])) == 6
