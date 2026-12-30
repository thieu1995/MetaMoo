"""Alternate decomposition guides and random archive guides with genetic search."""

from metamoo import MMOPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MMOPSO(epoch=5, pop_size=24, seed=42, local_probability=0.7)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
