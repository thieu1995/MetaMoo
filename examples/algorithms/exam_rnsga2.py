"""Refine Pareto ties by weighted distance to aspiration points."""

from metamoo import RNSGA2
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = RNSGA2(epoch=5, pop_size=24, seed=42, points=[[0.2, 0.8], [0.8, 0.2]], delta=0.15)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
