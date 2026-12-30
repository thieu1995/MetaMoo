import pytest

from metamoo import CAEAD, FloatVar, Problem


@pytest.mark.parametrize("variation,n", [("de", 8), ("ga", 4)])
def test_stable_front_triggers_extra_mating(variation, n):
    problem = Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0]), constraints=lambda x: [1.0])
    model = CAEAD(2, 8, variation=variation, seed=12, decay=0.25)
    model.solve(problem)
    assert model.tightening and model.epsilon == 0.75
    assert model.nfe_counter == 16 + 5 * n
