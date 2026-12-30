"""Allocate server capacity to four services with MOEA/D.

Run from the repository root after installing MetaMoo with
    python examples/exam_moead.py
"""

import numpy as np

from metamoo import MOEAD, FloatVar, ParallelCoordinatePlot, Problem


def build():
    def provision(capacity):
        # Minimize total rental cost and one shortfall score per service.
        cost = capacity.mean()
        return np.r_[cost, (1 - capacity) ** 2]

    problem = Problem(FloatVar([0] * 4, [1] * 4, name="reserved"), objectives=provision)
    # One weight per population member. Eight nearby weights share local improvements.
    return problem, MOEAD(epoch=30, pop_size=50, n_neighbors=8, aggregation="pbi", seed=42)


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # All five costs lie in [0, 1]. Use the largest cost to shortlist balanced designs.
    plans = sorted(solver.best_front, key=lambda a: max(a.objectives))
    print("Chosen capacities", plans[0].solution)
    print("Rental cost and service deficits", plans[0].objectives)
    ParallelCoordinatePlot(show_plot=True).plot(plans[:8], objectives=None)
