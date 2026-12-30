import numpy as np
import pytest

from metamoo import CMOQLMT


@pytest.mark.parametrize("learning", [0, 1])
def test_accounting(learning, capacity_problem):
    m = CMOQLMT(4, 10, learning=learning, seed=7)
    m.solve(capacity_problem)
    assert m.nfe_counter == 40 + (100 if learning else 40 + 5 * m.actions.count(2))
    assert np.all(m.q >= 0) and np.count_nonzero(m.q) > 0
