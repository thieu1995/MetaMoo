"""Minimize two smooth losses over a bounded design space with MTS.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_mts.py
"""

from metamoo import MTS, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Use short searches here. Increase probes and steps when evaluations are inexpensive.
    solver = MTS(epoch=2, pop_size=5, seed=42, probes=1, steps=1, foreground=2, tolerance=0.08)
    return problem, solver


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Look for a compromise near the diagonal. The exact equal-loss point is (0.5, 0.5).
    point = min(solver.best_front, key=lambda a: max(a.objectives))
    print("Compromise", point.solution)
    print("Losses", point.objectives)
    print("Objective evaluations", solver.nfe_counter)
