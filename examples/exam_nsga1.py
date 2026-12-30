"""Use rank selection and explicit genetic operators to allocate editing time.

Run from the repository root after installing MetaMoo with
    python examples/exam_nsga1.py
"""

from metamoo import NSGA1, ArithmeticCrossover, FloatVar, Problem, SwapMutator


def build():
    # Each value is the number of hours assigned to one section of a manuscript.
    # More work reduces estimated errors, with diminishing returns.
    def editing(hours):
        errors = sum(start / (1 + effort) for start, effort in zip([12, 6, 10, 4], hours))
        return hours.sum(), errors

    problem = Problem(FloatVar([0] * 4, [6] * 4, name="hours"), objectives=editing)
    # Arithmetic crossover blends two schedules. Swap mutation trades two sections' hours.
    solver = NSGA1(
        epoch=20,
        pop_size=40,
        seed=10,
        crossover=ArithmeticCrossover(crossover_rate=0.8),
        mutator=SwapMutator(mutation_rate=0.2),
    )
    return problem, solver


if __name__ == "__main__":
    problem, model = build()
    model.solve(problem)
    # Print a short, a medium and a long schedule in order of total time.
    plans = sorted(model.best_front, key=lambda a: a.objectives[0])
    for plan in (plans[0], plans[len(plans) // 2], plans[-1]):
        print(
            "Hours per section", plan.solution.round(1), "Total hours and estimated errors", plan.objectives
        )
