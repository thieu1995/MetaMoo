import numpy as np

from metamoo import CTAEA
from metamoo.algorithms.ctaea import convergence_indices, diversity_indices
from metamoo.core.benchmark import get_zdt1_problem


def test_convergence_prioritizes_feasible_and_drops_duplicates():
    x = np.array([[1, 0], [1, 0], [0, 1], [0.5, 0.5]])
    w = np.eye(2)
    rng = np.random.default_rng(1)
    assert set(convergence_indices(x, np.array([1, 1, 0, 0]), w, rng)) == {2, 3}
    keep = convergence_indices(x[:3], np.zeros(3), w, rng)
    assert 2 in keep and len(keep) == 2
    keep = convergence_indices(x, np.array([4, 3, 0, 2]), w, rng)
    assert len(keep) == 2 and 2 in keep


def test_diversity_prefers_unrepresented():
    x = np.array([[0.0, 1], [1, 0], [0.1, 1], [0.8, 0]])
    order = diversity_indices(x[[0, 2]], x, np.eye(2))
    assert order[0] == 3 and len(set(order)) == 2


def test_archives_and_shares():
    opt = CTAEA(3, 15, seed=6)
    opt.solve(get_zdt1_problem())
    assert len(opt.diversity.agents) == 15 and opt.nfe_counter == 60
    assert 0 < opt.shares().sum() <= 1
