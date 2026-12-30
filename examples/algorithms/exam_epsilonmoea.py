"""Evolve a steady-state population alongside an epsilon-box archive."""

from metamoo import EpsilonMOEA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = EpsilonMOEA(epoch=5, pop_size=24, seed=42, epsilon=[0.04, 0.06])
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
