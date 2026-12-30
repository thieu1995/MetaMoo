import numpy as np

from metamoo import BinaryVar, FloatVar, Problem, SparseEA


def test_binary_mask_and_probes():
    m = SparseEA(3, 9, seed=9)
    m.solve(Problem(BinaryVar(10), objectives=lambda x: (x.sum(), -x[0])))
    assert m.nfe_counter == 10 + 4 * 9
    np.testing.assert_array_equal(m.pop.get_solutions(), m.mask)
    assert m.fitness[0] < m.fitness[-1]


def test_real_masks_preserve_values():
    p = Problem(FloatVar([-1] * 8, [1] * 8), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    m = SparseEA(2, 10, seed=2)
    m.solve(p)
    assert m.nfe_counter == 70
    np.testing.assert_allclose(m.pop.get_solutions(), m.values * m.mask)
