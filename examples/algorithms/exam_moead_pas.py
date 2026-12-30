"""Choose an Lp scalarization separately for each direction."""

from metamoo import MOEADPaS
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADPaS(epoch=5, pop_size=24, seed=42, powers=(1, 2, 4, 8, float("inf")))
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
