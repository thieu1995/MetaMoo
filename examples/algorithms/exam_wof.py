"""Optimize shared weights for groups of decision variables.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_wof.py
"""

from metamoo import WOF
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use four groups for 30 variables. Each of the two anchor designs gets a separate search over
    # four weights, then shares the best directions.
    model = WOF(
        epoch=4, pop_size=12, seed=42, groups=4, interval=2, inner=2, anchors=2, weight_size=8, base="nsga2"
    )
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # Inspect a trade-off near f1 = 0.5. The analytical ZDT1 front gives the target f2.
    point = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    f1, f2 = point.objectives
    print("Objectives", point.objectives)
    print("Gap above the ZDT1 curve", f2 - (1 - f1**0.5))
