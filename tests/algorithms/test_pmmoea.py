import numpy as np

from metamoo import PMMOEA
from metamoo.algorithms.pmmoea import balanced, pattern_cost
from metamoo.core.benchmark import get_zdt1_problem


def test_upper_lower_containment():
    x = np.array([[1, 0], [1, 1]], bool)
    np.testing.assert_allclose(pattern_cost(x, x, True), [[0.5, 0], [0, 0.25]])
    np.testing.assert_allclose(pattern_cost(x, x, False), [[0, 0.25], [0.5, 0]])
    assert not balanced(np.zeros_like(x), x, 0.5, np.random.default_rng(3)).any()


def test_mining_is_not_charged_to_objective():
    model = PMMOEA(3, 13, patterns=6, mining_steps=1, seed=5)
    model.solve(get_zdt1_problem())
    assert 13 <= model.nfe_counter <= 13 + 18
    np.testing.assert_allclose(model.pop.get_solutions(), model.values * model.mask)
