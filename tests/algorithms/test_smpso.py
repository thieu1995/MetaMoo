import numpy as np

from metamoo import SMPSO
from metamoo.algorithms.smpso import constriction
from metamoo.core.benchmark import get_zdt1_problem
from metamoo.core.prototype import Agent


def test_speed_cap_and_boundary_damping():
    np.testing.assert_allclose(constriction([3, 4, 5]), [1, 1, 2 / (3 + np.sqrt(5))])
    m = SMPSO(2, 17, seed=0, mutation_fraction=0)
    m.solve(get_zdt1_problem())
    assert np.max(np.abs(m.velocities)) <= 0.5
    m.velocities.fill(0.4)
    m.move(np.ones_like(m.velocities), 1)
    np.testing.assert_allclose(m.velocities, 0.0004)


def test_memory_accepts_tradeoff():
    old = Agent(objectives=np.array([1.0, 2.0]))
    new = Agent(objectives=np.array([2.0, 1.0]))
    m = SMPSO(2, 12)
    assert m.update_personal_best([], old, new) is new
    assert m.update_personal_best([], old, old.copy()) is old
