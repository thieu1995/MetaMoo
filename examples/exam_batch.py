"""Minimize total cost and maximize the weakest output in a batch.

Run from the repository root after installing MetaMoo with
    python examples/exam_batch.py
"""

import numpy as np

from metamoo import NSGA2, FloatVar, Problem


def evaluate(x):
    # Each row of x is a candidate. Keep the row order and return two columns.
    return np.column_stack([(x**2).sum(axis=1), x.min(axis=1)])


if __name__ == "__main__":
    problem = Problem(
        FloatVar(np.zeros(4), np.ones(4)),
        objectives_batch=evaluate,
        directions=("min", "max"),
    )
    model = NSGA2(epoch=40, pop_size=50, seed=42)
    model.solve(problem)
    # The count includes 50 initial designs and 40 batches of 50 trials.
    print(model.nfe_counter, "evaluations")
    print("Cost, output", model.best_front[0].objectives)
