import numpy as np
import pytest

from metamoo import WVMOEAP
from metamoo.core.benchmark import get_zdt1_problem


def test_group_locality():
    m = WVMOEAP(1, 9, points=[[1, 0], [0, 1]], seed=3)
    m.solve(get_zdt1_problem())
    assert np.all(m.weights[:5, 0] > 1) and np.all(m.weights[5:, 1] > 1)
    assert m.neighbors[1].max() < 4 and m.nfe_counter == 18


def test_no_singletons():
    with pytest.raises(ValueError):
        WVMOEAP(2, 3, points=[[1, 2], [2, 1]])
