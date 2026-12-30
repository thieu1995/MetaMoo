import numpy as np

from metamoo import BiCo, FloatVar, Problem
from metamoo.algorithms.bico import angle_density


def test_angular_isolation():
    x = np.array([[1, 0], [1, 0.01], [1, 0.02], [0, 1]])
    assert angle_density(x).argmax() == 3


def test_infeasible_archive_filter_and_odd_mating():
    task = Problem(
        FloatVar([0, 0], [1, 1]), objectives=lambda x: (x[0], 1 - x[0]), constraints=lambda x: [x[0] + 1]
    )
    opt = BiCo(4, 11, seed=8)
    opt.solve(task)
    assert len(opt.infeasible) == 11 and opt.nfe_counter == 55
    assert all(a.cv > 0 for a in opt.infeasible)
    _, pairs = opt.mating()
    assert pairs.shape == (11, 2)
    for agent in opt.pop.agents:
        agent.violations = np.zeros(1)
    opt.update_infeasible(opt.pop.agents)
    assert not opt.infeasible
