import numpy as np
import pytest

from metamoo import EFRRR
from metamoo.algorithms.efrrr import restricted_ranks


def test_multiple_competitions_and_zero_weights():
    f = np.array([[0.1, 0], [0.2, 0], [0, 1]])
    assert restricted_ranks(f, np.eye(2), 1).tolist() == [0, 1, 0]
    assert restricted_ranks(f, np.eye(2), 2).tolist() == [0, 1, 0]


def test_neighbor_count():
    with pytest.raises(ValueError):
        EFRRR(2, 5, neighbors=6)
