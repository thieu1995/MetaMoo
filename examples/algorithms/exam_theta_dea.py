"""Rank candidates within reference clusters using theta dominance."""

from metamoo import ThetaDEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=4)
    model = ThetaDEA(epoch=5, pop_size=24, seed=42, theta=5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
