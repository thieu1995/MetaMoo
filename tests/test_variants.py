import numpy as np

import metamoo as mm


def test_plus_recomputes_dominated_neighborhoods():
    values = np.array([[0, 0], [1, 5], [2, 4], [3, 3], [5, 1], [6, 6]])
    scores, distances = mm.SPEA2Plus.fitness(values)
    assert set(mm.SPEA2Plus.survivors(scores, distances, 3)) == {0, 1, 4}
