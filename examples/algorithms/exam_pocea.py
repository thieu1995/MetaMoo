"""Paired offspring for a 100-variable resource constraint.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_pocea.py
"""

import numpy as np

from metamoo import POCEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Allocate 100 bounded resources. The mean allocation must be at most 0.5.
    task = Problem(
        FloatVar(np.zeros(100), np.ones(100)),
        objectives=lambda x: (np.mean(x**2), np.mean((1 - x) ** 2)),
        constraints=lambda x: [np.mean(x) - 0.5],
    )

    # Each direction considers five nearby candidates and produces a winner and a loser trial.
    model = POCEA(epoch=10, pop_size=30, k=5, seed=42)
    return task, model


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
        print("Lowest first objective among them", choice.objectives)
        print("Decision vector", choice.solution)
    else:
        print("Smallest total violation", min(a.cv for a in front))
