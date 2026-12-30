import numpy as np
import pytest

from metamoo import DNNSGA2


def test_nearest_other_candidate():
    model = DNNSGA2(2, 4, factor=3)
    x = np.array([[1], [2], [8], [11]])
    assert model.opponents(x, np.arange(4)).tolist() == [1, 0, 3, 2]


def test_tournament_excludes_self():
    with pytest.raises(ValueError):
        DNNSGA2(1, 5, factor=5)
