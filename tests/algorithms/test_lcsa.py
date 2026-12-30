import numpy as np
import pytest

from metamoo import LCSA, FloatVar, Problem


@pytest.mark.parametrize("base", ["nsga2", "nsga3", "smpso"])
def test_expanded_decisions_and_evaluation_budget(base):
    prob = Problem(
        FloatVar([0.0] * 11, [1.0] * 11),
        objectives=lambda x: (x.sum(), x @ x),
        constraints=lambda x: [x.sum() - 6],
        directions=("min", "max"),
    )
    s = LCSA(3, 7, base=base, seed=123, interval=2, inner=1)
    s.solve(prob)
    assert s.nfe_counter == 42
    for a in s.best_front:
        assert len(a.solution) == 11
        np.testing.assert_allclose(a.objectives, prob.objectives(a.solution))
        assert a.costs[1] == -a.objectives[1]
