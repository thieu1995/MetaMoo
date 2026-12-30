"""Rank by the best R2 scalarization position and adapt normalization from nadir history.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_mombi2.py
"""

import numpy as np

from metamoo import MOMBI2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3)

    # A window of five generations smooths the reference update. alpha is a variance threshold, so
    # adjust it when changing objective units.
    model = MOMBI2(epoch=8, pop_size=24, seed=42, record_size=5, alpha=0.5)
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
