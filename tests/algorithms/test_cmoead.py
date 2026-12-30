import numpy as np

from metamoo import CMOEAD, Agent, Population


def test_strict_violation_does_not_consult_fitness():
    m = CMOEAD(1, 4, max_replacements=3)
    m.pop = Population([Agent(violations=np.array([v])) for v in (0.0, 1.0, 2.0, 3.0)])
    trial = Agent(violations=np.array([1.0]))
    np.testing.assert_array_equal(m.replacements(trial, np.arange(4)), [2, 3])


def test_feasible_trial_beats_infeasible_incumbent():
    m = CMOEAD(1, 3)
    m.pop = Population([Agent(violations=np.array([1.0])) for _ in range(3)])
    trial = Agent(violations=np.array([0.0]))
    np.testing.assert_array_equal(m.replacements(trial, np.array([1, 2, 0])), [1])
