import numpy as np
import pytest

from metamoo import MOEADDCWV
from metamoo.algorithms.moead_dcwv import landmark, transform
from metamoo.core.benchmark import get_zdt1_problem


def test_mapping_and_diagonal():
    w = np.array([[0, 1], [0.25, 0.75], [0.5, 0.5]])
    np.testing.assert_allclose(transform(w, 0.5), w)
    np.testing.assert_allclose(transform(w, 0.2), [[0, 1], [0.1, 0.6], [0.2, 0.2]])
    assert landmark(np.array([[0, 1], [0.7, 0.7], [1, 0]])) == 0.7
    assert landmark(np.ones((4, 2))) == 0


@pytest.mark.parametrize("p", [0, 1, -1])
def test_static_and_dynamic_modes(p):
    opt = MOEADDCWV(3, 15, p=p, seed=15)
    opt.solve(get_zdt1_problem())
    np.testing.assert_allclose(opt.weights, transform(opt.base, opt.intermediate))
    assert np.isfinite(opt.scalarize(opt.costs, np.arange(15))).all()
