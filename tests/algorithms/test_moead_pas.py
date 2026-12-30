import numpy as np

from metamoo import MOEADPaS
from metamoo.algorithms.moead_pas import weighted_lp
from metamoo.core.benchmark import get_zdt1_problem


def test_infinity_and_negative_offsets():
    scores = weighted_lp(np.array([[-3, 4]]), np.ones(2), np.array([1, 2, np.inf]))
    np.testing.assert_allclose(scores, [7, 5, 4])
    assert np.isfinite(weighted_lp(np.array([1e10, 1e10]), np.zeros(2), 500)).all()


def test_choose_closest_minimizer():
    opt = MOEADPaS(4, 15, powers=[1, np.inf], seed=4)
    assert opt.choose_power(np.array([[0.0, 0.9], [0.5, 0.5]]), np.ones(2)) == np.inf
    opt.solve(get_zdt1_problem())
    assert np.isin(opt.p, opt.powers).all()
    opt.nadir = opt.ideal
    assert np.isfinite(opt.scalarize(opt.costs, np.arange(15))).all()
