import numpy as np

from metamoo import MOEADDYTS
from metamoo.algorithms.moead_dyts import beta_update
from metamoo.core.benchmark import get_zdt1_problem


def test_beta_discount():
    np.testing.assert_allclose(beta_update(np.ones(2), True, 3), [2, 1])
    np.testing.assert_allclose(beta_update(np.array([2, 1]), False, 3), [1.5, 1.5])


def test_credit_and_budget():
    opt = MOEADDYTS(5, 20, cap=8, seed=10)
    opt.solve(get_zdt1_problem())
    np.testing.assert_allclose(opt.posterior.sum(axis=1), np.minimum(2 + opt.uses, 8))
    assert np.all(opt.posterior > 0) and opt.uses.sum() == 100
    assert not opt.improved(opt.pop.agents[0], np.array([0]))
