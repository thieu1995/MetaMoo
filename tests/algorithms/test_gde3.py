import numpy as np

import metamoo as mm


def test_weak_replacement_in_both_paths():
    m = mm.GDE3(2, 4)
    a, b = [mm.Agent(objectives=np.array([1, 2])) for _ in range(2)]
    m.pop = mm.Population([a])
    assert m.compete(a, b) == [b]
    assert m.competition([b]) == [b]


def test_violations_use_pareto_order():
    a, b, c, d = [
        mm.Agent(objectives=[1, 1], violations=np.array(v)) for v in [(3, -1), (-2, 1), (1, 0), (0, 0)]
    ]
    m = mm.GDE3(2, 4)
    assert m.compete(a, b) == [a]
    assert m.compete(a, c) == [c]
    assert m.compete(a, d) == [d]
    assert m.non_dominated_sorting([a, b, c, d])[0] == [[3], [1, 2], [0]]


def test_recompute_gaps():
    m = mm.GDE3(1, 4, seed=7)
    pool = [mm.Agent(objectives=[x, 1 - x]) for x in [0, 0.2, 0.21, 0.22, 0.7, 1]]
    assert m.reduce(pool) == [pool[i] for i in [0, 3, 4, 5]]
