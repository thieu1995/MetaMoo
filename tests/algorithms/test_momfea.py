import numpy as np

from metamoo import MOMFEA, FloatVar, Problem


def test_task_dimensions_and_repeatability():
    p = Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0]))
    q = Problem(
        FloatVar([1, 1], [2, 2]), objectives=lambda x: (x.sum(), x[0], x[1]), directions=("max", "min", "min")
    )
    m = MOMFEA(3, 13, tasks=[q], rmp=0, seed=4)
    m.solve(p)
    np.testing.assert_array_equal(m.transfer, np.eye(2))
    assert m.nfe_counter == 52 and list(map(len, m.groups)) == [7, 6]
    old = np.array([a.solution for a in m.task_fronts[1]])
    assert old.shape[1] == 2 and old.min() >= 1
    m.solve(p)
    np.testing.assert_allclose(old, [a.solution for a in m.task_fronts[1]])
