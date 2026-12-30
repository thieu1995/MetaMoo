import numpy as np

from metamoo.algorithms.mtcmo import auxiliary, reduce_boundary
from metamoo.core.prototype import Agent


def test_midpoint():
    assert np.isclose(reduce_boundary(3, 0.5), np.exp(-6))
    assert reduce_boundary(1e-5, 0.2) < 1e-5


def test_priority_within_boundary():
    agents = [Agent(objectives=np.array([-x, -x]), violations=[x]) for x in [0.4, 0.1, 0.6, 0.3]]
    p, s = auxiliary(agents, 3, 0.2)
    np.testing.assert_allclose(p.get_cv(), [0.1, 0.3, 0.4])
    assert s[0] < s[1]
