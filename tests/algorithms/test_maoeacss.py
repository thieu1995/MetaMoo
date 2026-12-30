import numpy as np
import pytest

from metamoo import MaOEACSS
from metamoo.algorithms.maoeacss import angular_matrix, crowded_pair


def test_second_neighbor_breaks_angle_tie():
    d = np.array([[np.inf, 1, 5], [1, np.inf, 2], [5, 2, np.inf]])
    assert crowded_pair(d) == (1, 0)
    assert not np.isnan(angular_matrix(np.zeros((3, 2)))).any()


def test_threshold():
    with pytest.raises(ValueError):
        MaOEACSS(2, 10, threshold=-1)
