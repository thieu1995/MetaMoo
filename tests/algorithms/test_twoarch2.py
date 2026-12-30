import numpy as np

from metamoo import Agent, TwoArch2
from metamoo.core.benchmark import get_dtlz2_problem


def test_separate_capacities_and_odd_counts():
    m = TwoArch2(2, 11, capacity=5, seed=0)
    m.solve(get_dtlz2_problem())
    assert len(m.ca) == 5 and len(m.best_front) <= 11 and m.nfe_counter == 55


def test_maximin_midpoint():
    m = TwoArch2(1, 3)
    front = [Agent(objectives=np.array([i, 4 - i])) for i in range(5)]
    assert {a.costs[0] for a in m.diversity(front)} == {0, 2, 4}
