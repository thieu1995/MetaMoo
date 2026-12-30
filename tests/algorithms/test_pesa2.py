import numpy as np
import pytest

from metamoo import PESA2, FloatVar, Problem
from metamoo.utils.grid import cells, thin


def test_bins_and_truncation():
    groups = cells([[0, 1], [0.1, 1], [0.2, 1], [1, 1]], 2)
    assert [len(g) for g in groups] == [3, 1]
    remaining = thin(groups, 2, np.random.default_rng(4))
    assert len(remaining) == 2 and 3 in remaining
    with pytest.raises(ValueError):
        PESA2(2, 10, divisions=0)


def test_single_surviving_cell():
    p = Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], x[0]))
    model = PESA2(3, 11, seed=1)
    model.solve(p)
    assert model.nfe_counter == 44
    assert 1 <= len(model.pop.agents) <= 11
