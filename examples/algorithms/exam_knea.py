"""Prefer knees of each nondominated front within adaptive neighborhoods.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_knea.py
"""

import numpy as np

from metamoo import KnEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # Try rate=0.5 to target roughly half the front as knees. These candidates can help narrow a
    # decision maker's shortlist.
    model = KnEA(epoch=5, pop_size=24, seed=42, rate=0.5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # DTLZ2 has a unit-sphere front. A smaller radial gap means closer convergence.
    radii = np.linalg.norm([a.objectives for a in front], axis=1)
    print("Mean radial gap", np.mean(np.abs(radii - 1)))
    print("One objective vector", front[0].objectives)
