"""Maintain personal and ring archives using crowding in two spaces."""

from metamoo import RingPSOSCD
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = RingPSOSCD(epoch=5, pop_size=14, seed=42, memory=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
