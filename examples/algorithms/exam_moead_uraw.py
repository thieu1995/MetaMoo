"""Initialize random maximin directions and adapt them by sparsity."""

from metamoo import MOEADURAW
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3)
    model = MOEADURAW(epoch=5, pop_size=24, seed=42, candidates=500)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
