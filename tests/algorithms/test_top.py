import pytest

from metamoo import FloatVar, Problem, ToP


@pytest.mark.parametrize("residual,transition", [(1, 5), (-1, 2)])
def test_transition(residual, transition):
    m = ToP(5, 8, seed=3)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (1, 1), constraints=lambda x: (residual,)))
    assert m.transition == transition and m.nfe_counter == 48
