import numpy as np

from metamoo import ARMOEA, FloatVar, Problem
from metamoo.algorithms.armoea import projected_distances, removal_delta


def test_leave_one_out_accounts_for_shared_runner_up():
    def metric(d):
        penalty = d.min(axis=1)
        penalty[d.argmin(axis=0)] = 0
        return d.min(axis=0).sum() + penalty.sum()

    d = np.array([[1, 1, 6], [2, 2, 7], [3, 4, 1], [4, 5, 5]], float)
    exact = [metric(np.delete(d, i, axis=0)) - metric(d) for i in range(len(d))]
    np.testing.assert_allclose(removal_delta(d), exact)
    np.testing.assert_allclose(projected_distances(np.diag([2.0, 4.0]), np.eye(2)).diagonal(), 0, atol=1e-10)


def test_without_feasible_samples():
    solver = ARMOEA(2, 9, seed=4)
    solver.solve(
        Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0]), constraints=lambda x: [1 + x[0]])
    )
    assert solver.samples.shape == (0, 2)
    assert solver.nfe_counter == 27
