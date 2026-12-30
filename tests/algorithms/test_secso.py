import numpy as np
import pytest

from metamoo import SECSO
from metamoo.algorithms.secso import shrink


def test_soft_threshold():
    np.testing.assert_allclose(shrink([-2.0, 0.2, 3], 1.0), [-1, 0, 2])


@pytest.mark.parametrize("n", [3, 6, 7, 8])
def test_three_subswarms(n, capacity_problem):
    m = SECSO(2, n, seed=3)
    m.solve(capacity_problem)
    assert len(m.pop.agents) == n and len(m.elite) <= n
    assert m.nfe_counter > 5 * n
