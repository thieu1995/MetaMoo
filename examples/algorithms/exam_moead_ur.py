"""Adjust weights when progress stalls and refine clusters of solutions."""

from metamoo import MOEADUR
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3)
    model = MOEADUR(epoch=8, pop_size=24, seed=42, groups=3, interval=2, candidates=200)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
