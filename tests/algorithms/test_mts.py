import pytest

from metamoo import MTS, FloatVar, Problem


@pytest.mark.parametrize("width,grid", [(0.001, False), (1.0, True)])
def test_grid_stops(width, grid):
    p = Problem(FloatVar([0], [width]), objectives=lambda x: (x[0], x[0]))
    m = MTS(1, 4, probes=1, steps=1, foreground=1, seed=1)
    m.solve(p)
    assert (m.nfe_counter > 30) == grid
    assert len(m.active) == 1 and len(m.best_front) == 1
