"""Constrain total material while maximizing yield."""

from metamoo import NSGA2, FloatVar, Problem


def build():
    problem = Problem(
        FloatVar([0, 0], [1, 1]),
        directions=("min", "max"),
        objectives=lambda x: (x.sum(), x.prod()),
        constraints=lambda x: [x.sum() - 1.2, 0.2 - x[0]],
    )
    return problem, NSGA2(epoch=12, pop_size=31, seed=42)


if __name__ == "__main__":
    task, model = build()
    model.solve(task)
    print([a.objectives for a in model.best_front if a.feasible][:3])
