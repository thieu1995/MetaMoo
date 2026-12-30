import numpy as np
import pytest

from metamoo.algorithms.glmo import GLMO, LinkedMutation
from metamoo.core.benchmark import get_zdt1_problem


@pytest.mark.parametrize("grouping", ["consecutive", "ordered", "random"])
def test_linked_quantile(grouping):
    op = LinkedMutation(np.zeros(12), np.ones(12), 3, grouping, np.random.default_rng(123))
    for row in op.batch(np.full((4, 12), 0.5)):
        changed = row[row != 0.5]
        assert len(changed) == 4 and np.ptp(changed) == 0


@pytest.mark.parametrize("base", ["nsga2", "nsga3", "smpso"])
def test_engines(base):
    m = GLMO(3, 12, base=base, seed=33)
    m.solve(get_zdt1_problem())
    assert m.nfe_counter == 48 and isinstance(m.outer.mutator, LinkedMutation)
