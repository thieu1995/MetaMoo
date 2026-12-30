import numpy as np

from metamoo import CoMMEA
from metamoo.algorithms.commea import harmonic, prune, strength
from metamoo.core.benchmark import get_zdt1_problem


def test_local_strength_preserves_remote_designs():
    f = np.array([[0.0, 0], [1, 1], [1, 1]])
    x = np.array([[0.0], [0.001], [5.0]])
    assert strength(f, x)[2] == 0 < strength(f)[2]
    assert np.isfinite(harmonic(np.ones((4, 2)))).all()
    assert len(prune(x, f, 2, True)) == 2


def test_quarter_budget():
    m = CoMMEA(2, 8, seed=0)
    m.solve(get_zdt1_problem())
    assert m.nfe_counter == 16 + 20
