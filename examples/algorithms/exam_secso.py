"""Promote sparse decisions before competitions among three sub-swarms."""

from metamoo import SECSO
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3, k=60)
    model = SECSO(epoch=5, pop_size=24, seed=42, high=0.35, low=0)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
