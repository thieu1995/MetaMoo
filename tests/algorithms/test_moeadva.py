import numpy as np

from metamoo import MOEADVA, FloatVar, Problem


def test_block_and_neighbours():
    m = MOEADVA(2, 8, probes=6, checks=1, seed=2)
    m.solve(Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (x.sum(), 1 - x[0] + x[1])))
    np.testing.assert_array_equal(m.diverse, [0])
    np.testing.assert_allclose(m.pop.get_solutions()[:, 0], np.linspace(0, 1, 8))
    assert m.nfe_counter == 8 + 12 + 3 + 16


def test_diversity_only():
    m = MOEADVA(2, 8, probes=4, checks=1, seed=2)
    m.solve(Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0])))
    assert m.nfe_counter == 28
