"""Use CMOEA_MS to minimize cost and loss subject to two limits."""

from metamoo import CMOEA_MS, FloatVar, Problem


def build():
    problem = Problem(
        FloatVar([0, 0, 0], [1, 1, 1]),
        objectives=lambda x: (x @ x, (1 - x) @ (1 - x)),
        constraints=lambda x: (x.sum() - 1.8, 0.6 - x[0] - x[1]),
    )
    return problem, CMOEA_MS(epoch=6, pop_size=28, seed=42, variation="de", threshold=0.5)


if __name__ == "__main__":
    problem, model = build()
    model.solve(problem)
    print("Evaluations", model.nfe_counter)
    print("Feasible front", [a.objectives for a in model.best_front if a.feasible][:3])
