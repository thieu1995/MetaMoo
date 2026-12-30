import pytest

from metamoo import DSPCMDE, FloatVar, Problem


def test_final_preference():
    p = Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], x[0]), constraints=lambda x: (0.2 - x[0],))
    m = DSPCMDE(6, 10, seed=42)
    m.solve(p)
    assert m.preference == 0 and m.nfe_counter == 70
    with pytest.raises(ValueError):
        DSPCMDE(2, 3).solve(p)
