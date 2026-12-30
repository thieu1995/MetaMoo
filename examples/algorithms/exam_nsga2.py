"""Constrain total material while maximizing yield.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_nsga2.py
"""

from metamoo import NSGA2, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # The limits require total material <= 1.2 and at least 0.2 of the first material.
    problem = Problem(
        FloatVar([0, 0], [1, 1]),
        directions=("min", "max"),
        objectives=lambda x: (x.sum(), x.prod()),
        constraints=lambda x: [x.sum() - 1.2, 0.2 - x[0]],
    )

    # Minimize material and maximize yield. A negative constraint residual means spare capacity.
    model = NSGA2(epoch=12, pop_size=31, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # A constraint is satisfied at or below zero. Never assume a short run found feasibility.
    feasible = [a for a in front if a.cv == 0]
    if feasible:
        choice = min(feasible, key=lambda a: a.objectives[0])
        print("Feasible trade-offs", len(feasible))
        print("Material and yield at lowest feasible material cost", choice.objectives)
        print("Decision vector", choice.solution)
    else:
        print("Smallest total violation", min(a.cv for a in front))
