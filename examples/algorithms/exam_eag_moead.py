"""Pick a subset of projects with high benefit and low cost."""

import numpy as np

from metamoo import EAGMOEAD, BinaryVar, Problem, UniformFlipMutator


def build():
    bits = BinaryVar(n_vars=8)
    cost = np.array([4, 1, 6, 2, 7, 5, 6, 1])
    benefit = np.array([4, 3, 5, 4, 9, 8, 6, 3])

    def objectives(x):
        selected = bits.decode(x)
        return cost @ selected, -(benefit @ selected)

    task = Problem(bits, objectives=objectives)
    mutation = UniformFlipMutator(lb=bits.lb, ub=bits.ub, mutation_rate=0.5)
    return task, EAGMOEAD(epoch=10, pop_size=24, n_neighbors=5, seed=42, mutator=mutation)


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    for agent in solver.best_front[:5]:
        print("Cost", agent.objectives[0], "Benefit", -agent.objectives[1])
