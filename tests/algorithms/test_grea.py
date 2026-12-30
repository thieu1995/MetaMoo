import numpy as np

from metamoo.algorithms.grea import grid_coordinates, grid_selection


def test_bounds_and_degenerate_dimension():
    cells, offset = grid_coordinates(np.array([[0, 3], [1, 3], [0.5, 3]]), 4)
    np.testing.assert_array_equal(cells, [[0, 0], [3, 0], [2, 0]])
    assert np.isfinite(offset).all()


def test_same_cell_penalty():
    x = np.array([[0.0, 1], [0.0, 1], [1.0, 0]])
    assert set(grid_selection(x, 2, 5)) == {0, 2}
