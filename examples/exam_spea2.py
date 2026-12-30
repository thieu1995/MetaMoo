"""Decode integer shipping decisions from a SPEA2 mating archive.

Run from the repository root after installing MetaMoo with
    python examples/exam_spea2.py
"""

from metamoo import SPEA2, IntegerVar, Problem


class Shipping(Problem):
    def objectives(self, x):
        # Decode the continuous search coordinates before using parcel counts.
        north, south = self.decode_solution(x)["express"]
        extra_cost = 2 * north + 3 * south
        days_saved = north + 2 * south
        return extra_cost, days_saved


def build():
    # There are 60 northern and 40 southern orders eligible for express delivery.
    problem = Shipping(IntegerVar([0, 0], [60, 40], name="express"), directions=("min", "max"))
    # The mating archive can have a different size from the offspring batch.
    return problem, SPEA2(epoch=25, pop_size=50, archive_size=30, seed=42)


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # Show the integer decisions behind the five cheapest trade-offs.
    for plan in sorted(solver.best_front, key=lambda a: a.objectives[0])[:5]:
        print(task.decode_solution(plan.solution), "Extra cost and days saved", plan.objectives)
