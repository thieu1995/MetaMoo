import pytest

from metamoo import URCMO, FloatVar, Problem


@pytest.mark.parametrize("violation,expected", [(1.0, "pbest"), (-1.0, "transfer")])
def test_stage_and_odd_size(violation, expected):
    task = Problem(
        FloatVar([0.0, 0.0], [1.0, 1.0]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: [violation],
    )
    m = URCMO(4, 9, seed=4, warmup=36)
    m.solve(task)
    assert len(m.success) == 1 and m.mode == expected
    assert m.nfe_counter == 90 and len(m.helper.agents) == 9
