"""Select one representative per occupied reference vector by angle-penalized distance.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_rvea.py
"""

import numpy as np

from metamoo import RVEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Plan a pickup point on a rectangular site. Each district wants a short walk.
    districts = np.array([[0.1, 0.2], [0.9, 0.25], [0.45, 0.95]])

    def objectives(x):
        return np.linalg.norm(districts - x, axis=1)

    problem = Problem(FloatVar([0.0, 0.0], [1.0, 1.0], name="location"), objectives=objectives)

    # Alpha controls the growth of the angle penalty. Adapt directions every 20% of the run.
    model = RVEA(epoch=10, pop_size=28, seed=42, alpha=2, fr=0.2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Minimize the longest walk among the nondominated locations found.
    site = min(front, key=lambda a: max(a.objectives))
    print("Pickup coordinates", site.solution.round(3))
    print("Walking distances by district", site.objectives.round(3))
