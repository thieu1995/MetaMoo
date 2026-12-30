"""Optimize expected improvement for many subproblems with local Gaussian processes.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_moeadego.py
"""

import numpy as np

from metamoo import MOEADEGO, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Allocate a limited training effort across four skills. Each intensity is in [0, 1].
    # The scores below illustrate two teams with different skill priorities.
    weights = np.array([[0.5, 0.3, 0.1, 0.1], [0.1, 0.1, 0.3, 0.5]])

    def objectives(x):
        gaps = weights @ (1 - x) ** 2
        return x.mean(), gaps[0], gaps[1]

    problem = Problem(FloatVar([0.0] * 4, [1.0] * 4, name="intensity"), objectives=objectives)

    # Use four cheap DE sweeps to propose three distinct sites for true evaluation per epoch.
    model = MOEADEGO(epoch=3, pop_size=18, seed=42, initial=20, batch=3, inner=4, local=16)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Inspect a plan whose average training effort is near half of the full program.
    plan = min(front, key=lambda a: abs(a.objectives[0] - 0.5))
    print("Intensity for each skill", plan.solution.round(2))
    print("Mean effort and the two team skill gaps", plan.objectives)
    print("Objective evaluations", solver.nfe_counter)
