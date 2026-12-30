import numpy as np

from metamoo import CMOPSO
from metamoo.core.benchmark import get_zdt1_problem
from metamoo.core.prototype import Agent, Population


def test_angular_competition():
    m = CMOPSO(1, 3, elite_size=2, seed=0)
    m.pop = Population([Agent(objectives=np.array(cost)) for cost in ([1, 0], [0, 1], [4, 1])])
    np.testing.assert_array_equal(m.leaders(), [0, 1, 0])


def test_small_swarm_and_duplicate_truncation():
    m = CMOPSO(3, 4, seed=4)
    m.solve(get_zdt1_problem())
    assert m.velocities.shape == m.pop.get_solutions().shape
    assert m.nfe_counter == 16
    assert len(set(m.survival(m.pop.agents * 2))) == 4
