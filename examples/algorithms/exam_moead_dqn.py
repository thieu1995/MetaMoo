"""Learn operator values with experience replay and a target network."""

from metamoo import MOEADDQN
from metamoo.core.benchmark import get_zdt1_problem


def build():
    problem = get_zdt1_problem()
    model = MOEADDQN(epoch=3, pop_size=20, seed=42, hidden=(32, 16), batch_size=8)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    print("Evaluations", solver.nfe_counter)
    print("Front size", len(solver.best_front))
    print("First objective vector", solver.best_front[0].objectives)
