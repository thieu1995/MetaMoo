"""Optimize a non-convex front with strength-based selection.

Run from the repository root after installing MetaMoo with
    python examples/exam_spea2.py
"""

from metamoo import SPEA2
from metamoo.core.benchmark import get_zdt2_problem

if __name__ == "__main__":
    # Try archive_size=25 to test a smaller mating archive.
    model = SPEA2(epoch=30, pop_size=50, seed=42)
    model.solve(get_zdt2_problem())
    print("Non-dominated solutions:", len(model.best_front))
