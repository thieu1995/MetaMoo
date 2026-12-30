"""Optimize shared weights for groups of decision variables.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_wof.py
"""

import numpy as np

from metamoo import WOF, FloatVar, Problem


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

    # Use four groups for 30 variables. Each of the two anchor designs gets a separate search over
    # four weights, then shares the best directions.
    model = WOF(
        epoch=4, pop_size=12, seed=42, groups=4, interval=2, inner=2, anchors=2, weight_size=8, base="nsga2"
    )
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
