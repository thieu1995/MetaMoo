"""Link ordered group mutation to sparse mask updates."""

from metamoo import SparseEA2
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3, k=48)
    model = SparseEA2(epoch=5, pop_size=24, seed=42, groups=4, probes=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
