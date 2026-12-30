import numpy as np

from metamoo import GridMOPSO
from metamoo.core.benchmark import get_zdt1_problem
from metamoo.core.prototype import Agent


def test_sparse_box_preferred():
    m = GridMOPSO(1, 1000, divisions=2, seed=3)
    m.archive = [Agent(solution=np.array([i]), objectives=np.array([i, 10 - i])) for i in (0, 1, 2, 10)]
    assert 0.69 < np.mean(np.array(m.leader_indices()) == 3) < 0.81


def test_reflection_and_archive():
    m = GridMOPSO(2, 11, seed=7)
    m.solve(get_zdt1_problem())
    assert len(m.archive) <= 11 and m.nfe_counter == 33
    m.velocities[:] = 1.0
    np.testing.assert_allclose(m.move(m.pop.get_solutions() + 1, 1), 1)
    assert (m.velocities == -1).all()
