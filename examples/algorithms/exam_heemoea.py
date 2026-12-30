"""Minimize two smooth losses over a bounded design space with HeEMOEA.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_heemoea.py
"""

from metamoo import FloatVar, HeEMOEA, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Increase batch for parallel experiments. Only the cluster centers call the real objectives.
    solver = HeEMOEA(epoch=4, pop_size=16, seed=42, batch=3, inner=4)
    return problem, solver


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Look for a compromise near the diagonal. The exact equal-loss point is (0.5, 0.5).
    point = min(solver.best_front, key=lambda a: max(a.objectives))
    print("Compromise", point.solution)
    print("Losses", point.objectives)
    print("Objective evaluations", solver.nfe_counter)
