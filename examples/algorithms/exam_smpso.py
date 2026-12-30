"""Constrict particle speeds and limit each component to half its search range."""

from metamoo import SMPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = SMPSO(epoch=5, pop_size=24, seed=42, mutation_fraction=0.15)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
