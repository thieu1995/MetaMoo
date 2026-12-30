"""Evaluate the expected improvement matrix against every current Pareto point."""

from metamoo import EIMEGO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = EIMEGO(epoch=3, pop_size=24, seed=42, criterion="hypervolume", initial=20, inner=5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
