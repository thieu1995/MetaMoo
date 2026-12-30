import numpy as np

from metamoo import MOEADUR
from metamoo.algorithms.moead_ur import spread_schedule
from metamoo.core.benchmark import get_zdt1_problem
from metamoo.utils.clustering import kmeans


def test_duplicate_groups_and_zero_spread():
    values = np.zeros((5, 3))
    labels, centers = kmeans(values, 8, np.random.default_rng(1))
    assert centers.shape == (1, 3) and not labels.any()
    assert spread_schedule(values) == (12, 0.25, 0.05745)


def test_progress_trigger():
    opt = MOEADUR(4, 18, groups=1, interval=1, tolerance=1e20, seed=42, candidates=100)
    opt.solve(get_zdt1_problem())
    assert opt.adjustments == 2
    assert 0 < opt.local_evaluations <= 36
    assert opt.nfe_counter == 90 + opt.local_evaluations
    np.testing.assert_allclose(opt.costs, opt.pop.get_costs())
