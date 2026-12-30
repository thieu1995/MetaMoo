"""Clone sparsely surrounded nondominated solutions in proportion to crowding."""

from metamoo import NNIA
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = NNIA(epoch=5, pop_size=24, seed=42, active=8, clones=24)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
