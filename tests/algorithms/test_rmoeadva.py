import numpy as np

from metamoo import FloatVar, Problem
from metamoo.algorithms.rmoeadva import RMOEADVA, local_ranks


def test_local_order():
    f = np.array([[[0, 0], [1, 1], [0, 1]], [[0, 1], [1, 0], [0.5, 0.5]]])
    np.testing.assert_array_equal(local_ranks(f), [[0, 2, 1], [0, 0, 0]])


def test_zero_perturbation():
    m = RMOEADVA(2, 8, anchors=2, probes=4, radius=0, seed=3)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], x[0])))
    assert not m.high.any() and m.nfe_counter == 32
