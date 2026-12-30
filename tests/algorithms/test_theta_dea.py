import numpy as np

from metamoo.algorithms.theta_dea import theta_ranks


def test_extreme_prefers_angular_accuracy():
    w = np.eye(2)
    x = np.array([[0.4, 0.1], [1.0, 0], [0, 1.0]])
    np.testing.assert_array_equal(theta_ranks(x, w, 0), [1, 0, 0])


def test_theta_changes_inner_cluster_order():
    x = np.array([[0.3, 0.2], [0.4, 0.4]])
    w = np.array([[0.5, 0.5]])
    np.testing.assert_array_equal(theta_ranks(x, w, 0), [0, 1])
    np.testing.assert_array_equal(theta_ranks(x, w, 10), [1, 0])
