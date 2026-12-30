"""Compare each parent with the nearest of six distinct rival designs..

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_dnnsga2.py
"""

from metamoo import DNNSGA2, FloatVar, Problem


def objectives(x):
    # Either side of the origin is available for a sensor. The height adds installation cost.
    distance = abs(x[0])
    return distance + x[1] ** 2, (1 - distance) ** 2 + x[1] ** 2


def build():
    """Set up two equally useful placement regions and a seeded search."""
    # Opposite horizontal positions at the same height have identical costs.
    problem = Problem(FloatVar([-1, 0], [1, 1]), objectives=objectives)
    # factor=6
    model = DNNSGA2(epoch=5, pop_size=24, seed=42)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Count both sides in decision space. An objective-space plot can hide one of them.
    front = solver.best_front
    left = sum(a.solution[0] < 0 for a in front)
    print("Placements left and right", left, len(front) - left)
    print("One position and its costs", front[0].solution, front[0].objectives)
    print("Objective evaluations", solver.nfe_counter)
