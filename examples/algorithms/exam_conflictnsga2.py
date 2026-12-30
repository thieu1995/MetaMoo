"""Cycle between global selection and objective subspaces formed by correlation conflict."""

from metamoo import ConflictNSGA2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=5)
    model = ConflictNSGA2(epoch=8, pop_size=24, seed=42, groups=2, cycles=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
