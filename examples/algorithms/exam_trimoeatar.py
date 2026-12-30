"""Find equivalent decisions at two locations with TriMOEATAR.

After installing MetaMoo, run this file from the repository root with
    python examples/algorithms/exam_trimoeatar.py
"""

from metamoo import FloatVar, Problem, TriMOEATAR


def build():
    # The second coordinate can lie near -1 or +1 with the same objective values.
    def objectives(x):
        penalty = (x[1] ** 2 - 1) ** 2
        return x[0] + penalty, 1 - x[0] + penalty

    task = Problem(FloatVar([0, -2], [1, 2]), objectives=objectives)
    # Change radius to tune the minimum separation between decision niches.
    model = TriMOEATAR(epoch=10, pop_size=24, probes=8, checks=2, radius=0.12, seed=42)
    return task, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Count both signs separately, even if the two fronts overlap in objective space.
    x = [a.solution[1] for a in solver.best_front]
    print("Negative and nonnegative locations", sum(t < 0 for t in x), sum(t >= 0 for t in x))
    print("Evaluations including probes", solver.nfe_counter)
