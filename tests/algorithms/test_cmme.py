import numpy as np

from metamoo import CMME
from metamoo.algorithms.cmme import mating_scores
from metamoo.utils.ref_point import simplex_design


def test_nontrivial_infeasible_scores():
    f = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])
    s = mating_scores(f, np.array([1, 2, 3, 0]))
    assert s[0] == s[3] == 0 and 0 < s[1] < s[2]


def test_both_sides_of_target_size():
    opt = CMME(2, 4)
    opt.weights = simplex_design(2, 4)
    f = np.ones((8, 2))
    assert len(set(opt.select(f, np.zeros(8)))) == 4
    assert set(opt.select(f, np.arange(8))) == set(range(4))
