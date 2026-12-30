import numpy as np

from metamoo.algorithms.flea import FLEA, references


def test_distinct_references():
    assert len(set(references(np.ones((10, 3)), 0.5))) == 4


def test_odd_budget(capacity_problem):
    m = FLEA(10, 7, seed=3)
    m.solve(capacity_problem)
    assert m.nfe_counter == 77
