import pytest

from metamoo import MSCMO, FloatVar, Problem


@pytest.mark.parametrize("first", [1.0, -1.0])
def test_full_schedule(first):
    task = Problem(FloatVar([0], [1]), objectives=lambda x: (0, 1), constraints=lambda x: (-1, first))
    m = MSCMO(8, 8, window=1, seed=42)
    m.solve(task)
    assert m.count == 2 and m.strict and m.nfe_counter == 80
    if first > 0:
        assert m.priority[0] == 1
