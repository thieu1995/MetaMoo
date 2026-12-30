import numpy as np
import pytest

import metamoo as mm


def test_centered_refinement_and_pruning():
    solver = mm.ANSGA3(1, 6, n_divisions=2)
    solver.problem = mm.Problem(mm.FloatVar(), n_objs=2)
    solver.pop = mm.Population([])
    solver.post_initialization_hook()
    base = solver.ref_points.copy()
    solver.adapt(np.array([[0.33, 0.67], [0.67, 0.33], [0.5, 0.5]]))
    np.testing.assert_allclose(solver.ref_points[:3], base)
    assert len(solver.ref_points) == 5
    np.testing.assert_allclose(solver.ref_points[3:].mean(axis=0), [0.5, 0.5])
    solver.adapt(np.eye(2))
    np.testing.assert_array_equal(solver.ref_points, base)


def test_interval_and_repeated_points():
    with pytest.raises(ValueError):
        mm.ANSGA3(2, 10, interval=0)
    solver = mm.ANSGA3(2, 10, seed=0, n_divisions=2)
    solver.solve(mm.Problem(mm.FloatVar(), objectives=lambda x: (0.0, 0.0, 0.0)))
    assert len(solver.ref_points) == 6
    assert solver.nfe_counter == 30
