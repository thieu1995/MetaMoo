import numpy as np

from metamoo import RVEA, FloatVar, Problem
from metamoo.algorithms.rvea import apd_survivors
from metamoo.utils.vectors import vector_scores


def test_angular_penalty_and_feasible_precedence():
    x = np.array([[0.0, 2], [1.0, 0.5], [2.0, 0]])
    labels, scores = vector_scores(x, np.eye(2), 2)
    np.testing.assert_array_equal(labels, [1, 0, 0])
    np.testing.assert_allclose(scores[1], np.sqrt(1.25) * (1 + 2 * np.arctan(0.5) / (np.pi / 2)))
    np.testing.assert_array_equal(apd_survivors(x, np.eye(2), 0, np.array([0, 1, 0])), [2, 0])


def test_population_collapse_preserves_budget():
    opt = RVEA(3, 12, seed=2)
    opt.solve(Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (1, 1)))
    assert len(opt.pop.agents) == 1 and opt.nfe_counter == 48
    np.testing.assert_allclose(opt.vectors, opt.original)
