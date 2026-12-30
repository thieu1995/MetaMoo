"""Refine nondominated layers by PBI competition within reference directions."""

from metamoo import RPDNSGA2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=5)
    model = RPDNSGA2(epoch=5, pop_size=24, seed=42, penalty=5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
