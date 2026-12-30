"""Sample sparse stripes and vary values separately from zero patterns.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_snsga2.py
"""

import numpy as np

from metamoo import SNSGA2, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Two halls each have 51 candidate sensors. The first few locations in each
    # hall have the best coverage. A zero setting leaves a sensor switched off.
    strength = np.geomspace(1.0, 0.001, 51)

    def objectives(x):
        halls = x.reshape(2, -1)
        loss = (1 - halls) ** 2 @ strength / strength.sum()
        return x.mean(), loss[0], loss[1]

    n = 2 * len(strength)
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="power"), objectives=objectives)

    # Start with 70% to 95% zeros. The sparse operators evolve both support and active values.
    model = SNSGA2(epoch=5, pop_size=24, seed=42, sparsity=(0.7, 0.95))
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Each hall has a separate coverage loss. Inspect the power needed at active sites.
    plan = min(front, key=lambda a: max(a.objectives))
    halls = plan.solution.reshape(2, -1)
    print("Active sensors per hall", np.count_nonzero(halls, axis=1))
    print("Power and coverage losses", plan.objectives)
