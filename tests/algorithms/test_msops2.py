import numpy as np

from metamoo import MSOPS2, FloatVar, Problem
from metamoo.algorithms.msops2 import log_metrics, relative_score


def test_ratio_compares_to_second_and_ties():
    s = relative_score(np.log([[1, 4], [2, 2], [3, 2]]))
    np.testing.assert_allclose(np.exp(s), [0.5, 1, 1])
    f = np.array([[0.0, 1], [1.0, 0], [0.0, 0]])
    assert np.isfinite(log_metrics(f, f)).all()


def test_infeasible_start_uses_one_guide():
    m = MSOPS2(2, 8, seed=9)
    m.solve(
        Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0]), constraints=lambda x: (x[0] + 1,))
    )
    assert len(m.guides) == 1 and not len(m.targets)
