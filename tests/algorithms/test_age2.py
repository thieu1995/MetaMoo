import numpy as np

from metamoo.algorithms.age2 import curvature, geodesics, geometry


def test_asymmetric_newton_point():
    p = curvature(np.array([0.6, 0.8, 0.0]))
    np.testing.assert_allclose(p, 2.0, atol=1e-7)
    f = np.vstack((np.eye(3), [0.6, 0.8, 0.0]))
    np.testing.assert_allclose(geometry(f)[3], 2.0, atol=1e-7)


def test_projection_invariant_at_tiny_scale():
    x = np.array([[0.6, 0.8], [0.8, 0.6]])
    np.testing.assert_allclose(geodesics(x * 1e-200, 2.0), geodesics(x, 2.0))
    np.testing.assert_allclose(geodesics(np.ones((2, 4)), 1.0), 0.0)
