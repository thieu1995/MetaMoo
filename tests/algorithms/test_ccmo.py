import numpy as np
import pytest

from metamoo import CCMO, FloatVar, Problem
from metamoo.algorithms.spea2 import SPEA2


def test_objectives_and_violations_reverse_preference():
    x = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    assert SPEA2.fitness(x)[0].argmin() == 0
    assert SPEA2.fitness(x, cv=[2, 0, 0])[0].argmin() == 1


@pytest.mark.parametrize("op,budget", [("ga", 75), ("de", 120)])
def test_two_populations(op, budget):
    task = Problem(
        FloatVar([0, 0], [1, 1]), objectives=lambda x: tuple(x), constraints=lambda x: [0.5 - x[0]]
    )
    opt = CCMO(3, 15, seed=23, variation=op)
    opt.solve(task)
    assert opt.nfe_counter == budget
    assert len(opt.helper.agents) == len(opt.pop.agents) == 15
    assert all(a.feasible for a in opt.best_front)
    assert (opt.helper.get_cv() > 0).any()
