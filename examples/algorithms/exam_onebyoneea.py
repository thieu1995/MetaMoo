"""Select one point at a time and defer neighbors and dominated points."""

from metamoo import OneByOneEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=4)
    model = OneByOneEA(epoch=5, pop_size=24, seed=42, zeta=1.0)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
