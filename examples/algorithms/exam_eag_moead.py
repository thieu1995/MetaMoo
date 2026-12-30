"""Pick a subset of projects with high benefit and low cost.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_eag_moead.py
"""

import numpy as np

from metamoo import EAGMOEAD, BinaryVar, Problem, UniformFlipMutator


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each bit selects a project. Decode the mask before summing costs and benefits.
    bits = BinaryVar(n_vars=8)
    cost = np.array([4, 1, 6, 2, 7, 5, 6, 1])
    benefit = np.array([4, 3, 5, 4, 9, 8, 6, 3])

    def objectives(x):
        selected = bits.decode(x)
        return cost @ selected, benefit @ selected

    task = Problem(bits, objectives=objectives, directions=("min", "max"))
    mutation = UniformFlipMutator(lb=bits.lb, ub=bits.ub, mutation_rate=0.5)

    # The mutation changes encoded bits. Each subproblem uses a neighborhood of five weights.
    model = EAGMOEAD(epoch=10, pop_size=24, n_neighbors=5, seed=42, mutator=mutation)
    return task, model


if __name__ == "__main__":
    task, solver = build()
    # solve() starts a fresh run. best_front uses the archive when the solver maintains one.
    solver.solve(task)
    front = solver.best_front
    print("Objective evaluations", solver.nfe_counter)
    print("Returned trade-offs", len(front))
    # Directions preserve the original benefit sign in the output.
    for choice in sorted(front, key=lambda a: a.objectives[0])[:5]:
        print(
            "Selected projects", task.decode_solution(choice.solution), "Cost and benefit", choice.objectives
        )
