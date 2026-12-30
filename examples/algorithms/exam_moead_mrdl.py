"""Gate neighborhood replacements by maximum relative diversity loss."""

from metamoo import MOEADMRDL
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADMRDL(epoch=5, pop_size=24, seed=42, gamma=20, window=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
