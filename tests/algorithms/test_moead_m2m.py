import numpy as np

from metamoo import MOEADM2M
from metamoo.algorithms.moead_m2m import shrinking_step
from metamoo.core.benchmark import get_zdt1_problem
from metamoo.utils.ref_point import simplex_design


def test_uneven_sizes_and_local_mating():
    opt = MOEADM2M(3, 17, groups=4, seed=6)
    opt.solve(get_zdt1_problem())
    assert [len(b) for b in opt.blocks] == [5, 4, 4, 4]
    assert opt.nfe_counter == 68
    for group in opt.blocks:
        assert np.isin(opt.mates()[group], group).all()
    assert len(set(map(id, opt.pop.agents))) == 17


def test_directions_and_step_limit():
    w = simplex_design(3, 7)
    assert np.unique(w, axis=0).shape == (7, 3)
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    assert not shrinking_step(np.random.default_rng(2), (4, 3), 1.0).any()
