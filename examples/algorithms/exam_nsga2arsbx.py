"""Adapt the share of simulated binary crossovers performed in principal coordinates."""

from metamoo import NSGA2ARSBX
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3)
    model = NSGA2ARSBX(epoch=5, pop_size=25, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
