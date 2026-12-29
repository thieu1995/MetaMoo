"""Minimize total cost and maximize the weakest output in a batch."""
import numpy as np

from metamoo import FloatVar, NSGA2, Problem


def evaluate(x):
    return np.column_stack([(x**2).sum(axis=1), x.min(axis=1)])


if __name__ == "__main__":
    problem = Problem(
        FloatVar(np.zeros(4), np.ones(4)),
        objectives_batch=evaluate,
        directions=("min", "max"),
    )
    model = NSGA2(epoch=40, pop_size=50, seed=42)
    model.solve(problem)
    print(model.nfe_counter, "evaluations")
    print("Cost, output", model.best_front[0].objectives)
