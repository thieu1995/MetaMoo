"""Optimize distances along paired decision rays using set hypervolume.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_lsmof.py
"""

import numpy as np

from metamoo import LSMOF, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Set the fraction of server capacity reserved in each of 30 time slots.
    # The profile below is illustrative. Replace it with measured peak fractions.
    demand = np.linspace(0.25, 1.0, 30)

    def objectives(x):
        shortfall = np.maximum(demand - x, 0)
        return x.mean(), np.mean(shortfall**2)

    problem = Problem(
        FloatVar([0.0] * len(demand), [1.0] * len(demand), name="reserved"), objectives=objectives
    )

    # Three anchors give six rays. Each reduced epoch costs 6 × 8 × (1 + 2) real evaluations,
    # including the starting weights.
    model = LSMOF(epoch=5, pop_size=24, seed=42, anchors=3, weight_size=8, inner=2, fraction=0.6)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Select a plan near 40% average capacity and inspect its remaining shortfall.
    plan = min(front, key=lambda a: abs(a.objectives[0] - 0.4))
    print("Capacity in the first five slots", plan.solution[:5].round(2))
    print("Mean reservation and mean squared shortfall", plan.objectives)
    print("Objective evaluations", solver.nfe_counter)
