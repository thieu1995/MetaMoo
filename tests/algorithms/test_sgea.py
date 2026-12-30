import numpy as np

from metamoo import SGEA, FloatVar, Problem


def test_centroid_tie_and_current_environment():
    p = Problem(FloatVar([0], [1]))
    p.objectives = lambda x: (p.offset + x[0], p.offset + 1 - x[0])
    s = SGEA(3, 7, seed=7, advance=lambda p, i: setattr(p, "offset", int(i >= 2)))
    s.solve(p)
    assert s.changes == [2] and s.nfe_counter == 38
    assert np.isfinite(s.pop.get_solutions()).all()
    assert all(np.isclose(sum(a.objectives), 3) for a in s.archive)
    np.testing.assert_allclose(s.snapshots[0].get_costs().sum(1), 1)
