import numpy as np

from metamoo.algorithms.rpea import distances, gaps, match


def test_targets_reused_only_after_full_round():
    d = np.array([[0.0, 4], [1, 5], [5, 2], [8, 6]])
    assert match(d, 3) == [0, 2, 1]


def test_constant_objective_and_signed_distance():
    f = np.array([[1, 1], [2, 1], [3, 1]])
    assert not np.isnan(gaps(f)).any()
    assert distances(f, np.array([[4, 2]]))[0, 0] < 0
