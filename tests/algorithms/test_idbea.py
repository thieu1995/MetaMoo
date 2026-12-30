import numpy as np

from metamoo import IDBEA, Agent, Population
from metamoo.algorithms.idbea import axis_scale


def test_intercepts_and_singular_case():
    np.testing.assert_allclose(axis_scale(np.diag([2.0, 3.0, 1.0])), [2, 3, 1])
    np.testing.assert_allclose(axis_scale(np.zeros((4, 3))), 1.0)


def test_only_one_replacement():
    m = IDBEA(1, 3, seed=3)
    m.directions = np.eye(3)
    m.ideal = np.zeros(3)
    m.pop = Population([Agent(objectives=np.ones(3), violations=np.array([cv])) for cv in (0.0, 2.0, 2.0)])
    child = Agent(objectives=np.zeros(3), violations=np.zeros(1))
    m.offer(child)
    assert m.pop.agents.count(child) == 1
