"""Optimize a non-convex front with strength-based selection."""

from metamoo import SPEA2
from metamoo.core.benchmark import get_zdt2_problem

if __name__ == "__main__":
    model = SPEA2(epoch=30, pop_size=50, seed=42)
    model.solve(get_zdt2_problem())
    print("Non-dominated solutions:", len(model.best_front))
