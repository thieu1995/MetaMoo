"""Solve two tasks with different dimensions using MOMFEAII.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_momfeaii.py
"""

from metamoo import MOMFEAII, FloatVar, Problem


def build():
    # Each task has its own bounds, objectives and physical units.
    main = Problem(FloatVar([0, 0], [1, 1]), objectives=lambda x: (x @ x, (1 - x) @ (1 - x)))
    other = Problem(FloatVar([-1] * 3, [2] * 3), objectives=lambda x: (x @ x, abs(x.sum() - 2)))
    # Each pair learns its own transfer probability from the current populations.
    solver = MOMFEAII(epoch=6, pop_size=24, tasks=[other], seed=42)
    return main, solver


if __name__ == "__main__":
    main, solver = build()
    solver.solve(main)
    # Keep trade-offs separate. Each list uses its own problem's objective units.
    for i, front in enumerate(solver.task_fronts):
        print("Task", i, "trade-offs", len(front), "example design", front[0].solution)
    print("Total evaluations", solver.nfe_counter)
    print("Transfer probabilities", solver.transfer)
