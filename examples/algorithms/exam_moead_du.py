"""Distance-based replacement of a single neighboring subproblem."""

from metamoo import MOEADDU
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=5)
    model = MOEADDU(epoch=5, pop_size=24, seed=42, k=4, delta=0.9)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
