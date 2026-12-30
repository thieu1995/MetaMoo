"""Pairwise weak dominance with iterative crowding truncation."""

from metamoo import GDE3
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = GDE3(epoch=5, pop_size=24, seed=42, scale=0.5, cr=0.5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
