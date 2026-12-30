import numpy as np

from metamoo import MOEADPFE
from metamoo.algorithms.moead_pfe import nondominated_points, supported_rays
from metamoo.core.benchmark import get_dtlz2_problem


def test_support_rejects_gaps_and_outside():
    x = np.array([[0, 1], [0.1, 0.9], [0.9, 0.1], [1, 0]])
    rays = np.array([[0.05, 0.95], [0.5, 0.5]])
    np.testing.assert_allclose(supported_rays(x, rays, 0.2), rays[:1])
    triangle = np.eye(3) * 0.5 + 1 / 6
    rays = np.vstack((np.ones(3) / 3, np.eye(3)))
    np.testing.assert_allclose(supported_rays(triangle, rays, 1), rays[:1])


def test_block_filter():
    a = np.tile([0.2, 0.3, 0.4], (1024, 1))
    result = nondominated_points(np.vstack((a, [0.1, 0.2, 0.3])))
    np.testing.assert_allclose(result, [[0.1, 0.2, 0.3]])


def test_radial_estimate_and_true_budget():
    opt = MOEADPFE(4, 20, rays=64, frequency=0.25, alpha=np.inf, seed=5)
    opt.solve(get_dtlz2_problem(n_objs=3))
    assert opt.nfe_counter == 100 and opt.adjustments == 3
    np.testing.assert_allclose(opt.estimate(np.eye(3)).sum(axis=1), 1)
