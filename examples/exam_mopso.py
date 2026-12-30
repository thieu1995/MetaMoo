"""Use an external archive to choose a lighting plan.

Run from the repository root after installing MetaMoo with
    python examples/exam_mopso.py
"""

import numpy as np

from metamoo import MOPSO, FloatVar, Problem


def build():
    # Rows are desks, columns are lamps. Each coefficient gives the contribution at full power.
    light = np.array([[0.8, 0.2, 0.0], [0.1, 0.5, 0.4], [0.0, 0.2, 0.8]])

    def lighting(x):
        # Minimize power and maximize brightness at the darkest desk.
        return x.sum(), (light @ x).min()

    task = Problem(FloatVar([0] * 3, [1] * 3, name="lamps"), objectives=lighting, directions=("min", "max"))
    # Inertia retains velocity. c1 weights personal memory and c2 the archive leader.
    return task, MOPSO(epoch=30, pop_size=40, inertia_weight=0.5, c1=1.5, c2=1.5, seed=10)


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # The archive can remember useful decisions from earlier iterations.
    for plan in sorted(solver.best_front, key=lambda a: a.objectives[0])[::5]:
        print("Lamp settings", plan.solution.round(2), "Power and minimum brightness", plan.objectives)
