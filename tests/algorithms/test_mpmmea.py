import numpy as np

from metamoo import MPMMEA
from metamoo.algorithms.mpmmea import estimate, overlap
from metamoo.core.benchmark import get_zdt1_problem


def test_real_activity_frequencies():
    masks = np.eye(3, dtype=bool)
    np.testing.assert_allclose(estimate(masks), np.full(3, 1 / 3))
    assert overlap(masks[0], masks[1]) == 0
    assert overlap(masks[0], masks.any(0)) == 1


def test_restructuring_preserves_odd_budget():
    opt = MPMMEA(5, 13, interval=1, seed=5)
    opt.solve(get_zdt1_problem())
    assert sum(len(g.agents) for g in opt.groups) == 13
    np.testing.assert_allclose(opt.values * opt.mask, opt.pop.get_solutions())
