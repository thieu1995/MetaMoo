"""Couple an indicator archive with a Pareto archive spread by fractional distances."""

from metamoo import TwoArch2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=5)
    model = TwoArch2(epoch=5, pop_size=24, seed=42, capacity=18)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
