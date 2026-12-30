import numpy as np
import pytest

from metamoo import IBEA
from metamoo.algorithms.ibea import additive_epsilon, indicator_survivors


def test_directed_epsilon_and_shared_scale():
    x = np.array([[0, 0], [1, 2], [2, 4]])
    matrix = additive_epsilon(x)
    np.testing.assert_allclose(matrix, [[0, -0.5, -1], [0.5, 0, -0.5], [1, 0.5, 0]])
    loss = IBEA(1, 2, kappa=0.1).contributions(x)
    assert loss[0, 1] == 5 and loss[2, 1] == -5
    np.testing.assert_array_equal(indicator_survivors(loss, 2), [0, 1])


def test_tiny_kappa_and_duplicates():
    with pytest.raises(ValueError):
        IBEA(2, 4, kappa=0)
    model = IBEA(1, 3, kappa=1e-6)
    costs = np.array([[0, 1], [0.5, 0.5], [1, 0], [1, 1]])
    np.testing.assert_array_equal(indicator_survivors(model.contributions(costs), 3), [0, 1, 2])
    assert len(indicator_survivors(model.contributions(np.ones((6, 2))), 3)) == 3
