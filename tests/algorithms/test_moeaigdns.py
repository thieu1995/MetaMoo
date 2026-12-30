import numpy as np
from scipy.spatial.distance import cdist

from metamoo import MOEAIGDNS
from metamoo.algorithms.armoea import enhanced_survivors
from metamoo.core.prototype import Agent


def test_preserve_extremes_with_archive_cap():
    opt = MOEAIGDNS(1, 2)
    opt.reference_agents = []
    opt.refresh([Agent(objectives=np.array([i, 20 - i])) for i in range(21)])
    assert len(opt.references) == 10
    np.testing.assert_equal(opt.references[[0, -1]], [[0, 20], [20, 0]])


def test_fixed_reference_coverage():
    agents = [Agent(objectives=np.array(pair)) for pair in [(1, 2), (2, 1), (0, 3), (3, 0)]]
    refs = np.array([[1, 2], [3, 0]])
    chosen = enhanced_survivors(agents, 2, lambda x: cdist(x, refs))
    np.testing.assert_equal(chosen.get_costs(), refs)
