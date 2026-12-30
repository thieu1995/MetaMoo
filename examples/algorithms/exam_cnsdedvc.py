"""Classify variables by perturbation sensitivity and alternate two differential searches.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_cnsdedvc.py
"""

from metamoo import CNSDEDVC
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use small probe counts for a quick demonstration. Classification alone costs 30 × 2 × 3 × 2
    # evaluations on this problem.
    model = CNSDEDVC(epoch=1, pop_size=10, seed=42, anchors=2, probes=3, repeats=2, radius=0.03)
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
