import numpy as np
import pytest

from metamoo import SIBEAkEMOSS
from metamoo.algorithms.sibea_kemoss import objective_subset
from metamoo.core.benchmark import get_dtlz2_problem


def test_redundant_objectives():
    x = np.array([[0, 0, 1], [1, 1, 0], [0.5, 0.5, 0.5]])
    np.testing.assert_array_equal(objective_subset(x, 2), [0, 2])
    with pytest.raises(ValueError):
        objective_subset(x, 4)


def test_full_costs_are_preserved():
    opt = SIBEAkEMOSS(3, 12, seed=6, period=2)
    opt.solve(get_dtlz2_problem(4))
    assert opt.pop.get_costs().shape == (12, 4)
    assert len(set(opt.objective_set)) == 2
