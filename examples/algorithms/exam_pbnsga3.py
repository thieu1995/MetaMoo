"""Use a Pareto front of convergence and novelty to select expensive evaluations.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_pbnsga3.py
"""

import numpy as np

from metamoo import PBNSGA3
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=5)

    # Fit on 24 observations, then run four predicted NSGA-III updates before selecting new designs.
    model = PBNSGA3(epoch=3, pop_size=16, seed=42, initial=24, inner=4)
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
