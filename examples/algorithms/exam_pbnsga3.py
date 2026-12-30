"""Use a Pareto front of convergence and novelty to select expensive evaluations."""

from metamoo import PBNSGA3
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=5)
    model = PBNSGA3(epoch=3, pop_size=16, seed=42, initial=24, inner=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
