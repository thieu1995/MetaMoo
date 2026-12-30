import numpy as np

from metamoo import MOMBI2
from metamoo.algorithms.mombi2 import r2_rank


def test_window_variance_even_if_last_two_nadirs_match():
    m = MOMBI2(1, 3, record_size=3)
    m.ideal = np.zeros(2)
    m.upper = np.array([2.0, 3.0])
    m.cooldown = np.zeros(2, int)
    m.record = np.array([[2, 3], [8, 3], [2, 3]])
    m.update(np.array([[2.0, 3.0]]))
    np.testing.assert_equal(m.upper, [3, 3])


def test_scalarization_ranks_and_norm_tie_break():
    ranks, norm = r2_rank(np.array([[0, 1], [1, 0], [0.5, 0.5]]), np.eye(2))
    np.testing.assert_equal(ranks, [0, 0, 1])
    assert norm[2] > norm[1]
