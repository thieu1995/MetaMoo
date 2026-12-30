import numpy as np

from metamoo import SMSEMOA
from metamoo.utils.volume import exclusive_contributions


def test_preserve_ends_and_remove_duplicate():
    x = np.array([[0.0, 3], [1, 2], [1.1, 1], [3, 0]])
    opt = SMSEMOA(1, 4, seed=2)
    assert opt.victim(x) == 1
    assert opt.victim(np.vstack((x, x[0]))) == 4


def test_exact_and_sampled_volume():
    x = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    rng = np.random.default_rng(5)
    np.testing.assert_allclose(exclusive_contributions(x, np.full(3, 2.0), rng), [2, 2])
    y = np.column_stack((x, np.zeros(2)))
    np.testing.assert_allclose(exclusive_contributions(y, np.full(4, 2.0), rng, 40000), [4, 4], atol=0.15)
