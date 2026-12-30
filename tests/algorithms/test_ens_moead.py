import numpy as np
import pytest

from metamoo import ENSMOEAD
from metamoo.algorithms.ens_moead import selection_probabilities
from metamoo.core.benchmark import get_zdt1_problem


def test_success_rates():
    np.testing.assert_allclose(selection_probabilities([1, 4], np.array([2, 4])), [1 / 3, 2 / 3])
    np.testing.assert_allclose(selection_probabilities([0, 0], np.array([2, 0])), [0.5, 0.5])


def test_small_population_and_rolling_window():
    with pytest.raises(ValueError):
        ENSMOEAD(2, 10, sizes=[5, 11])
    opt = ENSMOEAD(4, 20, seed=5, learning_period=2)
    opt.solve(get_zdt1_problem())
    assert len(opt.window) == 2
    wins, trials = np.sum(opt.window, axis=0)
    assert trials.sum() == 40 and np.all(wins <= trials)
    np.testing.assert_allclose(opt.probabilities, selection_probabilities(wins, trials))
