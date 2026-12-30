import numpy as np

from metamoo import MaOEADDFC
from metamoo.algorithms.maoeaddfc import favorable


def test_translation_and_boundary():
    f = np.array([[4, 9], [5, 10], [7, 10]])
    ideal = np.array([4, 8])
    np.testing.assert_allclose(favorable(f, ideal), [1e-6, 2 / 3, 6 / 5])
    np.testing.assert_allclose(favorable(f - ideal, 0), favorable(f, ideal))


def test_diversity_only_and_coincident_points():
    opt = MaOEADDFC(1, 3, shortlist=1)
    opt.ideal = np.zeros(2)
    assert opt.split(np.array([[0, 1], [0, 1], [1, 0], [0.1, 0.9]]), 1, 1).tolist() == [2]
    assert len(set(opt.split(np.ones((5, 2)), 0, 3))) == 3
