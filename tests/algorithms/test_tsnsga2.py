import numpy as np

from metamoo import TSNSGA2
from metamoo.algorithms.tsnsga2 import levels


def test_levels():
    np.testing.assert_array_equal(levels(np.array([[0, 2], [0.5, 2], [1, 2]])), [1, 2, 4])


def test_stage_boundary(make_service_problem):
    stages = []

    class Trace(TSNSGA2):
        def on_iteration_end(self, epoch):
            stages.append(self.second_stage)

    m = Trace(9, 13, seed=1)
    m.solve(make_service_problem())
    assert stages == [False] * 6 + [True] * 3
    assert len(set(m.pop.agents)) == 13 and np.all(m.scores <= -1)
