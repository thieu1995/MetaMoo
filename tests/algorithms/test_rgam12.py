import numpy as np

from metamoo import RGAM12
from metamoo.core.benchmark import get_zdt1_problem


def test_separate_residuals():
    np.testing.assert_allclose(RGAM12.targets([[-1, 0], [2, 0], [4, 0]]), [[0, 0], [0.5, 0], [1, 0]])


def test_infill_only():
    m = RGAM12(2, 8, initial=10, batch=2, inner=3, seed=1)
    m.solve(get_zdt1_problem())
    assert m.nfe_counter == len(m.evaluated) == 14
    assert len(m.pop.agents) == 10
