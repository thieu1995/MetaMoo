import numpy as np
import pytest

from metamoo import CMOEA_MS, FloatVar, Problem
from metamoo.algorithms.cmoea_ms import transformed_fitness
from metamoo.utils.constraints import mean_violation


def test_zero_column_and_flat_objective():
    cv = mean_violation([[0, 2], [-1, 4], [0, -1]])
    np.testing.assert_allclose(cv, [0.25, 0.5, 0])
    scores = transformed_fitness(np.zeros((3, 2)), cv)
    assert np.isfinite(scores).all() and scores.argmin() == 2


@pytest.mark.parametrize("variation", ["ga", "de"])
def test_switch_with_same_optimizer(variation):
    opt = CMOEA_MS(3, 10, seed=5, variation=variation)
    for value, expected in [(1, "joint"), (-1, "priority")]:
        task = Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: tuple(x), constraints=lambda x: [value])
        opt.solve(task)
        assert opt.stage == expected and opt.nfe_counter == 40
