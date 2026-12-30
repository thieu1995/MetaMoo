"""Select informative variables and run a surrogate swarm in the reduced space."""

from metamoo import ADSAPSO
from metamoo.core.benchmark import get_dtlz2_problem


def build():
    problem = get_dtlz2_problem(n_objs=3, k=50)
    model = ADSAPSO(epoch=3, pop_size=24, seed=42, initial=32, batch=4, inner=6, beta=0.4)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
