import numpy as np

from metamoo import MPAES, Agent
from metamoo.core.benchmark import get_zdt1_problem


def test_tied_coordinate_dominance():
    old = Agent(objectives=np.array([1, 2]))
    child = Agent(objectives=np.array([1, 1]))
    m = MPAES(1, 4)
    archive = [old]
    assert m.offer(archive, child, [old])[0]
    assert archive == [child]
    assert not any(m.offer(archive, old, [child]))


def test_bounded_trials():
    m = MPAES(2, 6, moves=2, trials=3, seed=2)
    m.solve(get_zdt1_problem())
    assert 6 + 12 * 2 <= m.nfe_counter <= 6 + 12 * 5
    assert len(m.archive) <= 6
