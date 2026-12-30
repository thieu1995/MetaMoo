"""Balance walking distance and distance to a supply depot for a mobile kiosk.

Run from the repository root after installing MetaMoo with
    python examples/exam_mogwo.py
"""

import numpy as np

from metamoo import MOGWO, FloatVar, Problem


def build():
    customers = np.array([[1.0, 1.0], [4.0, 2.0], [2.0, 3.0]])
    depot = np.array([0.0, 0.0])

    def distances(location):
        walk = np.linalg.norm(customers - location, axis=1)
        return walk.mean(), np.linalg.norm(location - depot)

    task = Problem(FloatVar([0, 0], [4, 3], name="kiosk"), objectives=distances)
    # Each wolf follows three leaders sampled from the external archive.
    return task, MOGWO(epoch=30, pop_size=40, seed=10)


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Distances are in km. Prefer the shortest walk within 1.5 km of the depot.
    nearby = [a for a in solver.best_front if a.objectives[1] <= 1.5]
    if nearby:
        plan = min(nearby, key=lambda a: a.objectives[0])
        print("Kiosk location", plan.solution, "Mean walk and depot distance", plan.objectives)
    else:
        print("No archived location is within 1.5 km of the depot.")
