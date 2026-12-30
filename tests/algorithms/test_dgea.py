import pytest

from metamoo import DGEA
from metamoo.core.benchmark import get_zdt1_problem


@pytest.mark.parametrize("survival", ["rvea", "nsga2", "spea2", "ibea"])
def test_direction_budget(survival):
    m = DGEA(1, 12, references=2, survival=survival, seed=12)
    m.solve(get_zdt1_problem())
    assert m.nfe_counter == 44 and 0 < len(m.pop.agents) <= 12
