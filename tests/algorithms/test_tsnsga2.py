import numpy as np

from metamoo import TSNSGA2
from metamoo.algorithms.tsnsga2 import levels
from metamoo.core.benchmark import get_dtlz2_problem


def test_levels():
    np.testing.assert_array_equal(levels(np.array([[0, 2], [0.5, 2], [1, 2]])), [1, 2, 4])


def test_stage_boundary():
    stages = []

    class Trace(TSNSGA2):
        def on_iteration_end(self, epoch):
            stages.append(self.second_stage)

    m = Trace(9, 13, seed=1)
    m.solve(get_dtlz2_problem())
    assert stages == [False] * 6 + [True] * 3
    assert len(set(m.pop.agents)) == 13 and np.all(m.scores <= -1)
