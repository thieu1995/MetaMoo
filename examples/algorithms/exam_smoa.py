"""Refine a sampled trade-off curve with SMOA.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_smoa.py
"""

import numpy as np

from metamoo import SMOA, FloatVar, Problem


def build():
    # Each row is one previously discovered design. Replace this with your own decision matrix.
    designs = np.array([[0.0], [0.25], [0.75], [1.0]])
    problem = Problem(FloatVar([0], [1]), objectives=lambda x: (x[0] ** 2, (1 - x[0]) ** 2))
    # A single model fit supplies six new points chosen from 51 candidate directions.
    solver = SMOA(epoch=1, pop_size=6, designs=designs, directions=51, seed=42)
    return problem, solver


if __name__ == "__main__":
    task, model = build()
    model.solve(task)
    # Training designs are evaluated as well. Check how the solver filled the central gap.
    print("Evaluations including training data", model.nfe_counter)
    print("Sorted designs", np.sort(model.pop.get_solutions().ravel()))
