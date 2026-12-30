import numpy as np

from metamoo import EAGMOEAD
from metamoo.core.benchmark import get_zdt1_problem


def test_expired_credit_is_cleared():
    opt = EAGMOEAD(1, 10, learning_period=1, seed=6)
    opt.solve(get_zdt1_problem())
    opt.success[:] = 0
    opt.success[0, 3] = 2
    assert opt.probabilities().argmax() == 3 and opt.probabilities().min() > 0
    children = [a.copy() for a in opt.external]
    for a in children:
        a.objectives = a.objectives + 1000
    opt.learn(2, children, np.arange(10))
    assert not opt.success.any()
    np.testing.assert_allclose(opt.probabilities(), 0.1)


def test_external_population_budget():
    opt = EAGMOEAD(3, 12, seed=7)
    opt.solve(get_zdt1_problem())
    assert len(opt.external) == 12 and opt.nfe_counter == 48
    assert np.all(opt.success.sum(axis=1) <= 12)
    assert opt.aggregation == "weighted_sum"
