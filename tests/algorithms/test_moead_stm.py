import numpy as np
import pytest

from metamoo import MOEADSTM
from metamoo.algorithms.moead_stm import stable_assignment
from metamoo.core.benchmark import get_zdt1_problem


def test_displacement_and_ties():
    scores = np.array([[0, 1, 2], [0, 2, 1]])
    distances = np.array([[2, 1], [0, 1], [2, 1]])
    np.testing.assert_array_equal(stable_assignment(scores, distances), [1, 0])
    np.testing.assert_array_equal(stable_assignment(scores, distances * 0), [0, 2])


def test_unique_matching_and_clock():
    with pytest.raises(ValueError):
        MOEADSTM(2, 10, n_neighbors=2)
    opt = MOEADSTM(2, 10, seed=9, utility_period=3)
    opt.solve(get_zdt1_problem())
    assert opt.tick == 10 and opt.nfe_counter == 30
    assert len({id(a) for a in opt.pop.agents}) == 10
    np.testing.assert_allclose(opt.costs, opt.pop.get_costs())
    opt.costs[:] = opt.ideal
    assert len(set(opt.match(opt.costs))) == 10
