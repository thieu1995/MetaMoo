import numpy as np

from metamoo import MOEADDU, Agent


def test_trial_direction_independent_of_parents(capacity_problem):
    m = MOEADDU(1, 3, k=2, seed=3)
    m.solve(capacity_problem)
    m.ideal = np.array([5.0, 5.0])
    m.axis_scale = np.array([100.0, 1.0])
    m.costs = np.full((3, 2), 200.0)
    trial = Agent(objectives=np.array([55.0, 5.5]))
    assert m.nearest(trial.costs)[0] == 1
    np.testing.assert_array_equal(m.replacements(trial, np.array([0, 2])), [1])


def test_constant_direction(capacity_problem):
    m = MOEADDU(2, 4, seed=12)
    p = capacity_problem
    p.objectives = lambda x: (1, 1)
    m.solve(p)
    assert np.isfinite(m.axis_scale).all() and (m.axis_scale > 0).all()
    assert m.k == 4
