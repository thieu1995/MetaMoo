import numpy as np

from metamoo import MaOEARD
from metamoo.algorithms.maoeard import diversify, groups
from metamoo.core.benchmark import get_dtlz2_problem


def test_uneven_groups_and_restart():
    parts = groups(np.ones((11, 3)))
    assert list(map(len, parts)) == [4, 4, 3]
    np.testing.assert_equal(np.sort(np.concatenate(parts)), np.arange(11))
    solver = MaOEARD(4, 11, seed=3)
    solver.solve(get_dtlz2_problem(n_objs=3))
    assert solver.nfe_counter == 55 + 8
    assert len(solver.targets.agents) == 3


def test_inside_and_closest_exterior():
    f = np.array([[0, 1], [2, 3], [1.01, 0]])
    assert set(diversify(f, np.eye(2), 2)) == {0, 2}
    assert len(set(diversify(np.ones((6, 2)), np.eye(2), 3))) == 3
