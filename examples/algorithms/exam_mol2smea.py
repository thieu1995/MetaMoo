"""Minimize two smooth losses over a bounded design space with MOL2SMEA.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_mol2smea.py
"""

from metamoo import MOL2SMEA, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Set lines to the number of one-dimensional models per sector. sectors bounds the real evaluation cost.
    solver = MOL2SMEA(epoch=4, pop_size=16, seed=42, lines=3, sectors=2, inner=2)
    return problem, solver


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Look for a compromise near the diagonal. The exact equal-loss point is (0.5, 0.5).
    point = min(solver.best_front, key=lambda a: max(a.objectives))
    print("Compromise", point.solution)
    print("Losses", point.objectives)
    print("Objective evaluations", solver.nfe_counter)
