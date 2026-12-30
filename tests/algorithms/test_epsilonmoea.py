import numpy as np
import pytest

from metamoo import Agent, EpsilonMOEA


def test_same_box_and_dominated_boxes():
    m = EpsilonMOEA(2, 4)
    m.origin = np.zeros(2)
    m.width = np.ones(2)
    far, near, worse, other = [
        Agent(objectives=np.array(f)) for f in ([1.7, 0.3], [1.2, 0.4], [2.1, 1.2], [0.3, 1.7])
    ]
    for a in (far, near, worse, other):
        m.offer(a)
    assert m.archive == [near, other]
    m.offer(Agent(objectives=np.zeros(2)))
    assert len(m.archive) == 1


def test_invalid_grid():
    with pytest.raises(ValueError):
        EpsilonMOEA(1, 6, epsilon=[1, 0])
