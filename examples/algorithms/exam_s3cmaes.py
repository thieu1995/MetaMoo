"""Minimize two smooth losses over a bounded design space with S3CMAES.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_s3cmaes.py
"""

from metamoo import S3CMAES, FloatVar, Problem


def build():
    """Move between two conflicting preferred designs."""
    # Both coordinates are continuous. The two ideal designs are (0, 0) and (1, 1).
    problem = Problem(FloatVar([-1.0, -1.0], [2.0, 2.0]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    # Shorten classification and position search here. nfe_counter includes both and every subpopulation sample.
    solver = S3CMAES(epoch=4, pop_size=10, seed=42, probes=6, position_steps=3, batch=6)
    return problem, solver


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Look for a compromise near the diagonal. The exact equal-loss point is (0.5, 0.5).
    point = min(solver.best_front, key=lambda a: max(a.objectives))
    print("Compromise", point.solution)
    print("Losses", point.objectives)
    print("Objective evaluations", solver.nfe_counter)
