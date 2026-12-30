import numpy as np

from metamoo import ABSAEA, Agent
from metamoo.algorithms.absaea import training_ids
from metamoo.core.benchmark import get_dtlz2_problem


def test_training_has_no_duplicate_prefix():
    data = [Agent(objectives=np.array([i, i])) for i in range(20)]
    ids = training_ids(data, 9, np.random.default_rng(5))
    assert len(set(ids)) == 9
    np.testing.assert_equal(ids[:4], np.arange(4))


def test_respects_custom_mu():
    m = ABSAEA(3, 12, mu=2, initial=10, inner=2, seed=2)
    m.solve(get_dtlz2_problem())
    assert 13 <= m.nfe_counter <= 16 and 0 < m.variance_weight <= 1
