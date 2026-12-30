import numpy as np

from metamoo.algorithms.nnia import clone_counts


def test_paper_section_3_1():
    f = np.array([[1.0, 0], [0.9, 0.2], [0.6, 0.4], [0.2, 0.7], [0, 1.0]])
    np.testing.assert_array_equal(clone_counts(f, 40), [12, 4, 6, 6, 12])


def test_zero_and_infinite_crowding():
    np.testing.assert_array_equal(clone_counts(np.ones((4, 3)), 5), [2] * 4)
    np.testing.assert_array_equal(clone_counts(np.eye(2), 5), [3, 3])
