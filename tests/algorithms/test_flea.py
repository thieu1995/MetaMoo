import numpy as np

from metamoo.algorithms.flea import FLEA, references
from metamoo.core.benchmark import get_zdt1_problem


def test_distinct_references():
    assert len(set(references(np.ones((10, 3)), 0.5))) == 4


def test_odd_budget():
    m = FLEA(10, 7, seed=3)
    m.solve(get_zdt1_problem())
    assert m.nfe_counter == 77
