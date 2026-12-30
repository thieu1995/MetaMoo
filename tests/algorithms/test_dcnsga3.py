import numpy as np

from metamoo import DCNSGA3, FloatVar, Problem
from metamoo.algorithms.dcnsga3 import reduce_boundary


def test_boundary_independent_decay():
    initial = np.array([1.0, 100.0])
    path = np.array([reduce_boundary(initial, k / 10, 5) for k in range(11)])
    assert (np.diff(path, axis=0) <= 0).all()
    assert not path[-1].any()
    assert np.all(path[5] > reduce_boundary(initial, 0.5, 1))


def test_no_feasible_candidate_and_zero_initial_violation():
    problem = Problem(
        FloatVar([0, 0], [1, 1]), objectives=lambda x: tuple(x), constraints=lambda x: [x[0] + 1, -1]
    )
    opt = DCNSGA3(3, 15, seed=6)
    opt.solve(problem)
    assert opt.initial_boundary[1] == 1 and not opt.boundary.any()
    assert np.all(np.diff(opt.pop.get_cv()) >= 0)
    assert opt.nfe_counter == 60
