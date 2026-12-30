import numpy as np

from metamoo import MMOPSO
from metamoo.core.prototype import Agent


def test_random_guide_uses_whole_archive():
    m = MMOPSO(2, 100, seed=42, local_probability=0)
    m.ideal = np.zeros(2)
    m.archive = [Agent(objectives=np.array(f)) for f in ([0, 1], [1, 0], [0.5, 0.5])]
    assert set(m.guides()) == {0, 1, 2}


def test_directional_guides():
    m = MMOPSO(2, 2, seed=1, local_probability=1)
    m.ideal = np.zeros(2)
    m.w = np.eye(2)
    m.archive = [Agent(objectives=np.array(f)) for f in ([0, 1], [1, 0])]
    np.testing.assert_array_equal(m.guides(), [1, 0])
