"""Select informative variables and run a surrogate swarm in the reduced space.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_adsapso.py
"""

import numpy as np

from metamoo import ADSAPSO
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # DTLZ2 minimizes all objectives. Increase n_objs to study more trade-offs.
    problem = get_dtlz2_problem(n_objs=3, k=50)

    # Keep 40% of the variables. Six cheap swarm steps precede each batch of four true evaluations.
    model = ADSAPSO(epoch=3, pop_size=24, seed=42, initial=32, batch=4, inner=6, beta=0.4)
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
