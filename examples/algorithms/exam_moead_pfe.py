"""Estimate radial front shape and filter directions by an alpha shape."""

from metamoo import MOEADPFE
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADPFE(epoch=8, pop_size=24, seed=42, frequency=0.25, rays=256, alpha=0.35)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
