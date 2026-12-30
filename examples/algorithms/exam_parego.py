"""Search for expected improvement under random augmented Chebyshev weights."""

from metamoo import ParEGO
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3, k=2)
    model = ParEGO(epoch=4, pop_size=24, seed=42, initial=16, inner=8)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
