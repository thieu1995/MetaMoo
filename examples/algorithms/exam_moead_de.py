"""Differential trials with local or global bounded replacement."""

from metamoo import MOEADDE
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADDE(epoch=5, pop_size=24, seed=42, n_neighbors=5, delta=0.9, max_replacements=2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
