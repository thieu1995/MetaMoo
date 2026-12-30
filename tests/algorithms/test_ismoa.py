import numpy as np

from metamoo import ISMOA, FloatVar, Problem


def test_refit_after_one_point():
    task = Problem(FloatVar([0], [1]), objectives=lambda x: (x[0], 1 - x[0]))
    m = ISMOA(3, 6, designs=[[0], [1]], directions=5)
    m.solve(task)
    assert m.nfe_counter == 5 and m.nfe_per_epoch == 1
    np.testing.assert_allclose(np.sort(m.pop.get_solutions().ravel()), np.linspace(0, 1, 5), atol=1e-10)
