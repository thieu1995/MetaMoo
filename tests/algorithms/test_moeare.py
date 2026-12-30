import numpy as np

from metamoo import MOEARE
from metamoo.algorithms.moeare import Record, modal_selection
from metamoo.core.benchmark import get_zdt1_problem


def test_modal_assignment_and_no_record_reuse():
    records = [Record(i, [0, 0, 1], [i] * 3) for i in range(3)]
    assert modal_selection(records) == [0, 1]


def test_disturbances_count_and_nominal_outputs():
    model = MOEARE(1, 10, seed=17)
    problem = get_zdt1_problem()
    model.solve(problem)
    assert model.nfe_counter == 50
    for a in model.best_front:
        np.testing.assert_allclose(a.objectives, problem.objectives(a.solution))
