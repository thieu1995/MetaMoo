import numpy as np

from metamoo import DMOPSO
from metamoo.core.benchmark import get_zdt1_problem


def test_pbi_at_origin_and_axis():
    m = DMOPSO(2, 6)
    m.ideal = np.zeros(2)
    np.testing.assert_allclose(m.pbi([[0.0, 0.0], [2, 1]], np.array([1.0, 0.0])), [0, 7])


def test_reset_forgets_personal_history():
    m = DMOPSO(2, 9, seed=2)
    m.solve(get_zdt1_problem())
    m.ages.fill(m.max_age)
    m.evolve(3)
    assert not m.ages.any() and not m.velocities.any()
    np.testing.assert_allclose(m.pop_local.get_solutions(), m.pop.get_solutions())
    assert len(m.leaders.agents) == 9
