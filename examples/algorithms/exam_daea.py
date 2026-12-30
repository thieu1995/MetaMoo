"""Select a small set of informative features with DAEA.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_daea.py
"""

import numpy as np

from metamoo import DAEA, BinaryVar, Problem


def build():
    """Use a fixed train and validation split for every candidate."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(90, 12))
    y = (x[:, 0] + x[:, 5] - x[:, 8] > 0).astype(float)
    bits = BinaryVar(n_vars=x.shape[1], name="features")

    def objectives(v):
        # Fit a linear score on the first 60 rows. Include an intercept for empty masks.
        mask = bits.decode(v).astype(bool)
        data = np.column_stack((np.ones(len(x)), x[:, mask]))
        coef = np.linalg.lstsq(data[:60], y[:60], rcond=None)[0]
        error = np.mean((data[60:] @ coef >= 0.5) != y[60:])
        return mask.sum(), error

    # DAEA uses the feature count in the first column when breaking density ties.
    return Problem(bits, objectives=objectives), DAEA(epoch=8, pop_size=24, seed=42)


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Pick the smallest subset among those with the lowest validation error.
    best = min(solver.best_front, key=lambda a: tuple(a.objectives[::-1]))
    print("Column indices", np.flatnonzero(best.solution))
    print("Feature count and validation error", best.objectives)
    print("Objective evaluations", solver.nfe_counter)
