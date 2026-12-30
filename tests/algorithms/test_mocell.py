from metamoo import MOCell
from metamoo.algorithms.mocell import neighborhoods


def test_wrapping_and_prime_size():
    assert set(neighborhoods(16)[0]) == {0, 1, 3, 4, 5, 7, 12, 13, 15}
    assert set(neighborhoods(7)[0]) == {0, 1, 6}


def test_every_cell_has_local_parents(capacity_problem):
    m = MOCell(3, 15, feedback=2, seed=6)
    m.solve(capacity_problem)
    assert m.nfe_counter == 60
    for parents in m.mating():
        assert all(i in group for i, group in zip(parents, m.neighbors))
