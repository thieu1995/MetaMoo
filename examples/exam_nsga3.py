"""Locate a pickup point for three neighborhoods using NSGA-III.

Run from the repository root after installing MetaMoo with
    python examples/exam_nsga3.py
"""

import numpy as np

from metamoo import NSGA3, FloatVar, Problem, ScatterPlot


def build():
    # Coordinates are in km. Each neighborhood has its own walking-distance objective.
    neighborhoods = np.array([[0.0, 0.0], [4.0, 0.0], [1.0, 3.0]])

    def walking_distances(x):
        return np.linalg.norm(neighborhoods - x, axis=1)

    problem = Problem(FloatVar([0, 0], [4, 3], name="location"), objectives=walking_distances)
    # Eight divisions in three objectives create 45 reference directions.
    return problem, NSGA3(epoch=30, pop_size=45, n_divisions=8, seed=10)


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # A minimax preference gives priority to the neighborhood with the longest walk.
    plan = min(solver.best_front, key=lambda a: max(a.objectives))
    print("Pickup coordinates", plan.solution, "Distances in km", plan.objectives)
    # Plot objective distances. The decision itself is a two-dimensional location.
    ScatterPlot(show_plot=True).plot(solver.best_front, objectives=(1, 2, 3))
