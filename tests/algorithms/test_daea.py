import numpy as np
import pytest

from metamoo import DAEA, BinaryVar, Problem
from metamoo.core.benchmark import get_zdt1_problem


@pytest.mark.parametrize("d", [1, 40])
def test_binary_only_and_population_size(d):
    model = DAEA(3, 7, seed=0)
    model.solve(Problem(BinaryVar(d), objectives=lambda x: (x.sum(), 1 - x[0])))
    assert model.pop.get_solutions().shape == (7, d)
    assert np.isin(model.pop.get_solutions(), [0, 1]).all()


def test_reject_real():
    with pytest.raises(ValueError, match="binary"):
        DAEA(1, 8).solve(get_zdt1_problem())
