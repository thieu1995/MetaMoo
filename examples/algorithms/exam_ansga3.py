"""Adaptive simplex directions for crowded NSGA-III niches."""

from metamoo import ANSGA3
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3)
    model = ANSGA3(epoch=5, pop_size=24, seed=42, n_divisions=3)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
