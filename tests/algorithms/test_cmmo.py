import numpy as np

from metamoo import CMMO
from metamoo.algorithms.cmmo import margin_dominance


def test_symmetric_margin_independent_of_input_order():
    f = np.array([[1, 1], [1.1, 1.2], [3, 3]])
    d = margin_dominance(f, 0.5)
    assert not d[0, 1] and d[0, 2]
    np.testing.assert_equal(margin_dominance(f[::-1], 0.5), d[::-1, ::-1])


def test_odd_shared_batch(capacity_problem):
    model = CMMO(3, 9, seed=5)
    model.solve(capacity_problem)
    assert model.nfe_counter == 45
    assert len(model.helper.agents) == 9
