"""Use Kriging uncertainty and reference-vector coverage to select expensive evaluations."""

from metamoo import KRVEA
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3, k=3)
    model = KRVEA(epoch=3, pop_size=15, seed=42, initial=18, inner=4, mu=3)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
