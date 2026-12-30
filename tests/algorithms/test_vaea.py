import numpy as np

from metamoo.algorithms.vaea import angle_selection


def test_cap_and_earlier_front():
    x = np.eye(5)
    assert len(angle_selection(x, 0, 2)) == 2
    ids = angle_selection(np.ones((8, 3)), 2, 5)
    assert 0 in ids and 1 in ids and len(ids) == 5


def test_widest_direction():
    x = np.array([[1.0, 0], [0, 1], [0.3, 0.3], [0.2, 0.9]])
    np.testing.assert_array_equal(angle_selection(x, 2, 3), [0, 1, 2])
