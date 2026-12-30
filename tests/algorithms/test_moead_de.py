import numpy as np
import pytest

import metamoo as mm
from metamoo.core.benchmark import get_zdt1_problem


def test_target_difference_and_random_reset():
    m = mm.MOEADDE(2, 6, seed=4, mutation_rate=0)
    m.problem = mm.Problem(mm.FloatVar([0, 0], [1, 1]), n_objs=2)
    trial = m.differential(np.array([0.8, 0.3]), np.ones(2), np.zeros(2))
    np.testing.assert_allclose(trial, [1.3, 0.8])
    trial = m.perturb(trial)
    assert 0 < trial[0] < 1 and trial[1] == 0.8


def test_replacement_cap():
    m = mm.MOEADDE(1, 10, max_replacements=2, seed=4)
    m.solve(get_zdt1_problem())
    child = mm.Agent(np.zeros(30), np.array([-2.0, -1.0]))
    assert len(m.offer(child, np.arange(10))) == 2
    assert m.nfe_counter == 20
    with pytest.raises(ValueError):
        mm.MOEADDE(1, 10, cr=2)
