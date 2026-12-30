"""Paired offspring for a 100-variable resource constraint."""

import numpy as np

from metamoo import POCEA, FloatVar, Problem


def build():
    task = Problem(
        FloatVar(np.zeros(100), np.ones(100)),
        objectives=lambda x: (np.mean(x**2), np.mean((1 - x) ** 2)),
        constraints=lambda x: [np.mean(x) - 0.5],
    )
    return task, POCEA(epoch=10, pop_size=30, k=5, seed=42)


if __name__ == "__main__":
    task, model = build()
    model.solve(task)
    print("Feasible solutions", sum(a.feasible for a in model.best_front))
    print("Evaluations", model.nfe_counter)
