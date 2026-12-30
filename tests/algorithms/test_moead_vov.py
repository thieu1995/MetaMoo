import numpy as np

from metamoo import MOEADVOV
from metamoo.algorithms.moead_vov import representatives, virtual_vectors
from metamoo.core.benchmark import get_zdt1_problem


def test_block_projection_and_coverage():
    x = np.array([[0.0, 0.0], [1, 0.1], [0.2, 1.0]])
    rays = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    np.testing.assert_allclose(virtual_vectors(x, rays, 0.25, block=1), np.eye(2))
    points = np.array([[1, 0], [0, 1], [0.5, 0.5], [0.1, 0.9]])
    np.testing.assert_allclose(representatives(points, 3), points[:3])


def test_virtual_points_have_no_evaluation_cost():
    opt = MOEADVOV(4, 16, period=1, updates=2, rays=80, seed=21)
    opt.solve(get_zdt1_problem())
    assert opt.nfe_counter == 80 and opt.adjustments == 2
    np.testing.assert_allclose(opt.weights.sum(axis=1), 1)
    np.testing.assert_allclose(opt.costs, opt.pop.get_costs())
    opt.external = opt.external[:1]
    opt.adapt()
    assert opt.adjustments == 2
