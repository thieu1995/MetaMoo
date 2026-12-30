"""Sample swarm leaders by inverse occupancy of repository cells."""

from metamoo import GridMOPSO
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = GridMOPSO(epoch=5, pop_size=24, seed=42, divisions=6)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
