import pytest

from metamoo import LSMOF
from metamoo.core.benchmark import get_zdt1_problem


@pytest.mark.parametrize("op", ["ga", "de"])
def test_reduced_then_full_space(op):
    s = LSMOF(3, 9, anchors=2, inner=2, weight_size=4, fraction=0.5, variation=op, seed=9)
    s.solve(get_zdt1_problem())
    assert s.nfe_counter == 9 + 4 * 4 * 3 + 18
    assert s.pop.get_solutions().shape == (9, 30)
