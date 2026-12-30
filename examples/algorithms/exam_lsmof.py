"""Optimize distances along paired decision rays using set hypervolume.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_lsmof.py
"""

from metamoo import LSMOF
from metamoo.core.benchmark import get_zdt1_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # ZDT1 minimizes two conflicting objectives over 30 real variables in [0, 1].
    problem = get_zdt1_problem()

    # Three anchors give six rays. Each reduced epoch costs 6 × 8 × (1 + 2) real evaluations,
    # including the starting weights.
    model = LSMOF(epoch=5, pop_size=24, seed=42, anchors=3, weight_size=8, inner=2, fraction=0.6)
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
