"""Inspect a five-objective DTLZ2 approximation.

Run from the repository root after installing MetaMoo with
    python examples/exam_moead.py
"""

import numpy as np

from metamoo import MOEAD
from metamoo.core.benchmark import get_dtlz2_problem

if __name__ == "__main__":
    # Each of the 50 weights uses its eight nearest weights for local replacement.
    model = MOEAD(epoch=30, pop_size=50, n_neighbors=8, seed=42)
    model.solve(get_dtlz2_problem(5))
    # DTLZ2 reaches its theoretical front when the objective vector has unit norm.
    radii = np.linalg.norm([a.objectives for a in model.best_front], axis=1)
    print("Mean distance to the unit sphere:", np.mean(radii - 1))
