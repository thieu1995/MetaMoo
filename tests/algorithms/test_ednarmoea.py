import numpy as np

from metamoo import EDNARMOEA
from metamoo.algorithms.ednarmoea import DropoutModel
from metamoo.core.benchmark import get_zdt1_problem


def test_stochastic_estimates_and_constant_output():
    x = np.eye(4)
    model = DropoutModel(x, x[:, :2], np.random.default_rng(5))
    model.fit(x, x[:, :2], 3)
    mean, std = model.predict(x, 20)
    assert mean.shape == (4, 2)
    assert (std > 0).all()


def test_actual_budget_and_only_observations():
    opt = EDNARMOEA(2, 9, initial=12, inner=2, draws=5, steps=3, batch=2, seed=9)
    opt.solve(get_zdt1_problem())
    assert 12 < opt.nfe_counter == len(opt.evaluated) <= 16
    assert not any(hasattr(a, "uncertainty") for a in opt.best_front + opt.pop.agents)
