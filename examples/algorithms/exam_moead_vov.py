"""Estimate front coverage with projected virtual objective vectors."""

from metamoo import MOEADVOV
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADVOV(epoch=5, pop_size=24, seed=42, period=2, updates=2, rays=256)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
