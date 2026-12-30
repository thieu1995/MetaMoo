"""Steer hypervolume selection with accepted and rejected trade-offs."""

from metamoo import ISIBEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = ISIBEA(epoch=5, pop_size=14, seed=42, point=[0.6, 0.3], interactions=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
