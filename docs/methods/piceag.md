# PICEA-g

**Coevolve candidate solutions and aspirational objective vectors.** A goal is met when every cost is at or below the target. Solutions share credit for each goal. Goals met by exactly one candidate receive the highest fitness. `n_goals` defaults to 100 per objective.

## Example

Run `python examples/algorithms/exam_piceag.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, PICEAg, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each service has several independent queues. A decision reserves a fraction
    # of the available capacity for every queue, ordered by service.
    n_services = 2
    n_queues = 6

    def objectives(x):
        # Minimize average capacity and one mean squared service deficit per service.
        allocation = x.reshape(n_services, n_queues)
        deficits = np.mean((1 - allocation) ** 2, axis=1)
        return np.r_[x.mean(), deficits]

    n = n_services * n_queues
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="capacity"), objectives=objectives)

    # Try more goals to sample user preferences more densely. The goals are generated internally and
    # never call the objective function.
    model = PICEAg(epoch=5, pop_size=24, seed=42, n_goals=40)
    return problem, model


if __name__ == "__main__":
    task, solver = build()
    solver.solve(task)
    # best_front uses the external archive when the optimizer maintains one.
    front = solver.best_front
    # Prefer a solution that keeps both cost and the worst service deficit small.
    plan = min(front, key=lambda a: max(a.objectives))
    print("Mean reserved capacity", plan.objectives[0])
    print("Deficit for each service", plan.objectives[1:])
    print("Queue allocations", plan.solution.round(2))
```

## Reference and implementation review

[R. Wang, R. C. Purshouse, and P. J. Fleming, Preference-inspired coevolutionary algorithms for many-objective optimization, IEEE Transactions on Evolutionary Computation, 2013, 17(4): 474-494](https://doi.org/10.1109/TEVC.2012.2204264).

The supplied code generates NGoal vectors but retains only N after selection. Python preserves the configured goal count independently of population size. A range-based margin avoids reversed sampling bounds with negative costs. The archive uses MetaMoo's normalized nearest-neighbor truncation and only contains nondominated solutions.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/piceag.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_piceag.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_piceag.py) · [Catalogue](index.md)
