import numpy as np
import pytest

from metamoo.algorithms.gfmmoea import GFMMOEA, intersection


def test_projection():
    x = np.array([[0, 0], [2, 0], [3, 4]], float)
    np.testing.assert_allclose(
        intersection(x, np.array([2, 2]), np.array([1, 1])), [[0, 0], [1, 0], [0.6, 0.8]]
    )


def test_period():
    assert GFMMOEA(10, 10, frequency=0).period == 1
    with pytest.raises(ValueError):
        GFMMOEA(10, 10, theta=1.1)
