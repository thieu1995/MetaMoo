"""Prioritize solutions Pareto-comparable to an aspiration point."""

from metamoo import GNSGA2
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = GNSGA2(epoch=5, pop_size=24, seed=42, point=[0.4, 0.7])
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
