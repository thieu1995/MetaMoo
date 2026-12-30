import numpy as np

from metamoo.algorithms.moeapsl import MOEAPSL, latent_masks
from metamoo.core.benchmark import get_zdt1_problem


def test_fixed_mask_and_odd_size():
    mask = np.array([[0, 1, 1], [0, 1, 0]], bool)
    out = latent_masks(mask, [0, 1], [1, 0], 2, 3, np.random.default_rng(6))
    np.testing.assert_array_equal(out[:, :2], mask[:, :2])
    solver = MOEAPSL(3, 13, seed=1)
    solver.solve(get_zdt1_problem())
    assert solver.nfe_counter == 52 and 0.1 <= solver.rho <= 0.9
    np.testing.assert_allclose(solver.pop.get_solutions(), solver.values * solver.mask)
