"""Track a moving production target with DNSGA2.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_dnsga2.py
"""

from metamoo import DNSGA2, FloatVar, Problem


def build():
    """Build a repeatable schedule and a solver that checks for changes."""
    problem = Problem(FloatVar([0.0, 0.0], [1.0, 1.0]))
    problem.target = 0.2

    def advance(task, epoch):
        # Epoch zero resets the schedule even when solve() is called a second time.
        task.target = 0.2 if (epoch // 3) % 2 == 0 else 0.8

    def objectives(x):
        # The first control trades cost for output. The second tracks the changing target.
        penalty = (x[1] - problem.target) ** 2
        return x[0] + penalty, 1 - x[0] + penalty

    problem.objectives = objectives
    # Refresh one fifth of the population by mutation after each detected change.
    model = DNSGA2(epoch=8, pop_size=20, seed=42, advance=advance, response="mutation", fraction=0.2)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Compare the final controls only to the most recent target.
    print("Change detected at epochs", solver.changes)
    print("Objective evaluations including checks", solver.nfe_counter)
    print("Final target", task.target)
    print(
        "Mean tracking error",
        sum(abs(a.solution[1] - task.target) for a in solver.best_front) / len(solver.best_front),
    )
