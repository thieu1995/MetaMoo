"""Choose a guide for each particle by angular competition between elites."""

from metamoo import CMOPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = CMOPSO(epoch=5, pop_size=24, seed=42, elite_size=8)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
