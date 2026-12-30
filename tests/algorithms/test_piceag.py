import numpy as np

from metamoo import PICEAg
from metamoo.algorithms.piceag import credit
from metamoo.core.benchmark import get_zdt1_problem


def test_shared_credit_and_goal_rarity():
    with np.errstate(divide="raise"):
        s, g = credit(np.eye(2), np.array([[0, 0], [1, 0], [1, 1]]))
    np.testing.assert_allclose(s, [1.5, 0.5])
    np.testing.assert_allclose(g, [0.5, 1, 0.5])


def test_goal_budget_independent_of_population():
    opt = PICEAg(3, 10, n_goals=3, seed=8)
    opt.solve(get_zdt1_problem())
    assert opt.goals.shape == (3, 2)
    assert opt.nfe_counter == 40
