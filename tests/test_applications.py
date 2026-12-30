"""Check how an application turns a returned front into decisions."""

import runpy
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_reuse_printing_front_for_different_throughput_targets(tmp_path):
    example = runpy.run_path(str(EXAMPLES / "exam_nsga2.py"))
    task, solver = example["build"]()
    solver.solve(task)
    count = solver.nfe_counter
    front = solver.best_front
    for target in (50, 70, 90):
        plan = example["choose"](front, target)
        assert plan is not None
        a, b = task.decode_solution(plan.solution)["speeds"]
        power, output = plan.objectives
        assert power == pytest.approx(1.5 * a**2 + 0.6 * b**2)
        assert output == pytest.approx(60 * a + 40 * b)
        assert output >= target
        assert all(p.objectives[0] >= power or p.objectives[1] < target for p in front)
        assert example["choose"](front, output).objectives[0] == power
    assert example["choose"](front, 101) is None
    chart = tmp_path / "printing.png"
    example["plot_choice"](solver, 70, chart)
    assert chart.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert solver.nfe_counter == count


def test_shipping_front_uses_integer_parcels_and_positive_days_saved():
    example = runpy.run_path(str(EXAMPLES / "exam_spea2.py"))
    task, solver = example["build"]()
    solver.solve(task)
    assert any(plan.objectives[1] > 0 for plan in solver.best_front)
    for plan in solver.best_front:
        parcels = task.decode_solution(plan.solution)["express"]
        assert np.issubdtype(parcels.dtype, np.integer)
        north, south = parcels
        assert 0 <= north <= 60 and 0 <= south <= 40
        np.testing.assert_array_equal(plan.objectives, [2 * north + 3 * south, north + 2 * south])
        np.testing.assert_array_equal(plan.costs, plan.objectives * [1, -1])
