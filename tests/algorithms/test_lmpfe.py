import numpy as np

from metamoo.algorithms.lmpfe import allocate, partition, project


def test_region_coverage_precedes_nearest_fallback():
    x = np.array([[0.3, 0], [3.0, 0]])
    labels = allocate(x, np.array([[0.2, 0], [0.6, 0]]), np.array([0.05, 0.4]))
    assert labels.tolist() == [1, 1]
    assert len(partition(np.ones((5, 2)), 3)[0]) == 1


def test_radial_intersection_on_two_power_surfaces():
    x = np.array([[1.0, 1], [1.0, 1], [0.0, 0]])
    y = project(x, np.array([[1, 1], [2, 2], [2, 2]]))
    np.testing.assert_allclose(y, [[0.5, 0.5], [2**-0.5, 2**-0.5], [0, 0]])
