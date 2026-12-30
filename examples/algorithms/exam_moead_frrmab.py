"""Select four differential operators by recent fitness-rate rank."""

from metamoo import MOEADFRRMAB
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADFRRMAB(epoch=5, pop_size=30, seed=42, window=16, decay=0.9)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
