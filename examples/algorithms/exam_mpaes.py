"""Combine local Pareto archived evolution strategies with repeated recombination."""

from metamoo import MPAES
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MPAES(epoch=3, pop_size=10, seed=42, moves=3, trials=4, failures=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
