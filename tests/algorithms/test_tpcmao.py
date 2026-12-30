import pytest

from metamoo import FloatVar, Problem, TPCMaO


@pytest.mark.parametrize("residual", [-1.0, 1.0])
def test_extreme_feasibility_rates(residual):
    m = TPCMaO(3, 7, seed=2)
    m.solve(
        Problem(
            FloatVar([0], [1]),
            objectives=lambda x: (x[0], 1 - x[0], x[0] ** 2),
            constraints=lambda x: (residual,),
        )
    )
    assert m.nfe_counter == 63 and m.epsilon == 0
    assert bool(m.archive) == (residual < 0)
