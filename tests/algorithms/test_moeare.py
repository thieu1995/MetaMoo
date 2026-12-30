import numpy as np

from metamoo import MOEARE
from metamoo.algorithms.moeare import Record, modal_selection


def test_modal_assignment_and_no_record_reuse():
    records = [Record(i, [0, 0, 1], [i] * 3) for i in range(3)]
    assert modal_selection(records) == [0, 1]


def test_disturbances_count_and_nominal_outputs(capacity_problem):
    model = MOEARE(1, 10, seed=17)
    problem = capacity_problem
    model.solve(problem)
    assert model.nfe_counter == 50
    for a in model.best_front:
        np.testing.assert_allclose(a.objectives, problem.objectives(a.solution))
