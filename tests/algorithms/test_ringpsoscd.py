import numpy as np

from metamoo import RingPSOSCD
from metamoo.algorithms.ringpsoscd import gaps
from metamoo.core.prototype import Agent


def test_boundary_rules():
    x = np.array([[0, 4], [1, 4], [4, 4]])
    np.testing.assert_allclose(gaps(x, True), [0.5, 1, 1.5])
    np.testing.assert_allclose(gaps(x, False), [1, 1, 0])


def test_ring_preserves_multiple_preimages():
    m = RingPSOSCD(1, 5)
    m.personal = [[Agent(solution=np.array([i]), objectives=np.ones(2))] for i in range(5)]
    groups = m.neighborhoods()
    assert {a.solution[0] for a in groups[0]} == {4, 0, 1}
    assert {a.solution[0] for a in groups[-1]} == {3, 4, 0}
