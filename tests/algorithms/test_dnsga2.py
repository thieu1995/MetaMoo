import numpy as np
import pytest

from metamoo import DNSGA2, FloatVar, Problem


@pytest.mark.parametrize("response", ["mutation", "random"])
def test_constraint_change_only(response):
    p = Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0]))
    p.constraints = lambda x: [x[0] - p.limit]
    m = DNSGA2(
        4, 10, seed=17, response=response, advance=lambda task, i: setattr(task, "limit", float(i < 2))
    )
    m.solve(p)
    assert m.changes == [2] and m.nfe_counter == 64
    assert np.all(m.snapshots[0].get_cv() == 0)
    np.testing.assert_allclose(m.pop.get_cv(), m.pop.get_solutions()[:, 0])
