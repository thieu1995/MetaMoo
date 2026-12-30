"""Pareto-rank trial points by predicted convergence and novelty."""

from metamoo import PBRVEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3, k=3)
    model = PBRVEA(epoch=4, pop_size=18, seed=42, inner=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
