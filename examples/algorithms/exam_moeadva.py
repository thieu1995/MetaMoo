"""Minimize two smooth losses over a bounded design space with MOEADVA.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_moeadva.py
"""

from metamoo import MOEADVA, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Changing x[0] trades one loss against the other. Reducing abs(x[1]) helps both.
    problem = Problem(
        FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x[0] + x[1] ** 2, 1 - x[0] + x[1] ** 2)
    )
    # Minimize travel and effort. The first variable creates a trade-off and the second can improve both losses.
    solver = MOEADVA(epoch=4, pop_size=12, seed=42, probes=6, checks=2)
    return problem, solver


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # The equal-loss optimum is (0.5, 0). Check both coordinates.
    point = min(solver.best_front, key=lambda a: max(a.objectives))
    print("Compromise", point.solution)
    print("Losses", point.objectives)
    print("Objective evaluations", solver.nfe_counter)
