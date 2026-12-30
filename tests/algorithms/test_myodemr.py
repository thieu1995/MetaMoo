import numpy as np

from metamoo import MyODEMR
from metamoo.algorithms.myodemr import restrict
from metamoo.core.benchmark import get_zdt1_problem


def test_half_range_and_fixed_variable():
    v = restrict(np.full((4, 3), 100.0), np.array([2, 0, 4]), np.random.default_rng(2))
    np.testing.assert_equal(v, np.tile([1, 0, 2], (4, 1)))


def test_reuse_targets():
    m = MyODEMR(2, 11, targets=1, seed=0)
    m.solve(get_zdt1_problem())
    assert len(set(m.pop.agents)) == 11
