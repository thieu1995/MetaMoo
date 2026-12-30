import numpy as np

from metamoo import FloatVar, Problem
from metamoo.algorithms.mgsaea import MGSAEA, targets


def test_three_resolutions_and_switch():
    f = np.ones((2, 2))
    assert targets(f, -f, True)[0] == "objectives"
    assert targets(f, f, True)[0] == "aggregate"
    assert targets(f, f * [1, -1], True)[0] == "individual"
    task = Problem(FloatVar([0.0], [1.0]), objectives=lambda x: (1.0, 1.0), constraints=lambda x: [x[0], -1])
    m = MGSAEA(3, 10, gap=1, batch=2, inner=2, seed=3)
    m.solve(task)
    assert m.modes == ["objectives", "individual", "individual"]
    assert len(m.pop.agents) == 10
