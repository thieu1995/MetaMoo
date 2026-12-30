"""Mate inside toroidal neighborhoods and feed archive solutions back to cells."""

from metamoo import MOCell
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOCell(epoch=5, pop_size=25, seed=42, feedback=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
