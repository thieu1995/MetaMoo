"""Use optimistic Kriging predictions to maximize S-metric improvement."""

from metamoo import SMSEGO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = SMSEGO(epoch=3, pop_size=12, seed=42, initial=15, inner=4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
