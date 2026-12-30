import pytest

from metamoo import DGEA


@pytest.mark.parametrize("survival", ["rvea", "nsga2", "spea2", "ibea"])
def test_direction_budget(survival, capacity_problem):
    m = DGEA(1, 12, references=2, survival=survival, seed=12)
    m.solve(capacity_problem)
    assert m.nfe_counter == 44 and 0 < len(m.pop.agents) <= 12
