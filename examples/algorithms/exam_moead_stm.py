"""Match subproblems and candidate solutions using two preference orders."""

from metamoo import MOEADSTM
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADSTM(epoch=5, pop_size=30, seed=42, n_neighbors=5)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
