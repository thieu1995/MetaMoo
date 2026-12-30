import numpy as np

from metamoo import SNSGA2
from metamoo.algorithms.snsga2 import stripes
from metamoo.core.benchmark import get_zdt1_problem


def test_stripe_coverage():
    mask = stripes(4, 8, (0.75, 0.75))
    assert mask.sum(axis=1).tolist() == [2] * 4
    assert mask.sum(axis=0).tolist() == [1] * 8


def test_mismatch_preserves_single_active_sibling():
    m = SNSGA2(2, 9, seed=3)
    m.solve(get_zdt1_problem())
    a = np.ones((4, m.problem.n_dims))
    y = m.sparse_cross(a, 1 - a)
    assert np.all(y[:4] + y[4:] == 1)
    assert np.all((y == 0) | (y == 1))
    assert m.nfe_counter == 27
