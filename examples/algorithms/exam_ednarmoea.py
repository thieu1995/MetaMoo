"""Select expensive evaluations using dropout uncertainty and adaptive reference coverage.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_ednarmoea.py
"""

from metamoo import EDNARMOEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Use 30 initial evaluations and at most 3 more per epoch. The short inner search and training
    # schedule keep this demo quick.
    model = EDNARMOEA(epoch=3, pop_size=24, seed=42, initial=30, batch=3, inner=3, steps=12, draws=10)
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
