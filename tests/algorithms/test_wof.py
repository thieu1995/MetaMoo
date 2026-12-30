import numpy as np
import pytest

from metamoo import WOF
from metamoo.algorithms.wof import transform
from metamoo.core.benchmark import get_zdt1_problem


def test_piecewise_endpoints():
    x = np.array([0.4, 0.6, 0.7])
    np.testing.assert_allclose(transform(x, np.arange(3), 0, 1, "piecewise"), [0, 0.6, 1])


@pytest.mark.parametrize("base", ["nsga2", "nsga3", "moead", "smpso", "random"])
def test_real_evaluation_accounting(base):
    opt = WOF(2, 8, base=base, anchors=1, interval=1, inner=1, weight_size=6, seed=7)
    opt.solve(get_zdt1_problem())
    assert opt.nfe_counter == 24 + 12 + 8
    assert opt.pop.get_solutions().shape == (8, 30)
