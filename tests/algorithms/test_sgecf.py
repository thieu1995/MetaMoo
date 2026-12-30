import numpy as np

from metamoo import SGECF


def test_support_corrections_and_probe_budget(capacity_problem):
    m = SGECF(2, 14, probes=1, seed=123)
    task = capacity_problem
    m.solve(task)
    assert m.nfe_counter == 2 * task.n_dims + 42
    m.target = 4
    for side in (1, -1):
        row = np.full(task.n_dims, side < 0)
        m.adjust(row, side)
        assert row.sum() == 4
    np.testing.assert_allclose(m.pop.get_solutions(), m.values * m.mask)
