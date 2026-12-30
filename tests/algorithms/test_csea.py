import numpy as np

from metamoo.algorithms.csea import CSEA, labels
from metamoo.core.benchmark import get_zdt1_problem


def test_strict_dominance_and_infill():
    f = np.array([[0, 0], [0, 1], [1, 1]])
    assert labels(f, f[:1]).tolist() == [True, True, False]
    m = CSEA(3, 10, initial=14, inner=2, references=2, seed=42)
    m.solve(get_zdt1_problem())
    assert len(m.evaluated) == m.nfe_counter == 17
    assert len(m.pop.agents) == 10
