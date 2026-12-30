import numpy as np
import pytest

from metamoo import MOEADFRRMAB
from metamoo.algorithms.moead_frrmab import four_de, rank_credit
from metamoo.core.benchmark import get_zdt1_problem


def test_de_equations_and_credit():
    donors = np.arange(1, 6)
    np.testing.assert_allclose([four_de(i, 10, donors) for i in range(4)], [9.5, 9, 13.5, 14])
    np.testing.assert_allclose(rank_credit(np.array([1, 2, 0, 0]), 0.5), [0.2, 0.8, 0, 0])
    assert not rank_credit(np.zeros(4), 1.0).any()


def test_rolling_rewards_and_usage():
    with pytest.raises(ValueError):
        MOEADFRRMAB(2, 5)
    opt = MOEADFRRMAB(3, 20, seed=7, window=8)
    opt.solve(get_zdt1_problem())
    assert len(opt.outcomes) == 8 and opt.uses.sum() == 60 and opt.uses.min() > 0
    assert all(0 <= r <= 2 for _, r in opt.outcomes)
