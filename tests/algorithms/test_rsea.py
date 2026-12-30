import numpy as np

from metamoo import RSEA
from metamoo.algorithms.rsea import radar


def test_radial_center_and_scale_invariance():
    labels, xy = radar(np.array([[0, 0, 0], [1, 1, 1], [1, 0, 0], [3, 0, 0]]), 4)
    np.testing.assert_allclose(xy, [[0.5, 0.5], [0.5, 0.5], [1, 0.5], [1, 0.5]])
    assert labels[2] == labels[3]


def test_single_remaining_slot():
    opt = RSEA(1, 3)
    opt.ideal = np.zeros(4)
    opt.upper = np.ones(4)
    opt.divisions = 2
    assert opt.split(np.eye(4), 2, 1).tolist() == [2]
