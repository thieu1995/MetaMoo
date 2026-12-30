# BiGE

**Balance proximity and crowding with a second two-goal Pareto sort.** Mating compares normalized proximity and sharing penalties. Survival first accepts complete Pareto fronts in the original objectives and re-ranks the splitting front in the two goals. Neighborhood radius is N raised to −1/M. A seed controls both tournament ties and symmetric sharing ties.

## Example

Run `python examples/algorithms/exam_bige.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import BiGE, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each service has several independent queues. A decision reserves a fraction
    # of the available capacity for every queue, ordered by service.
    n_services = 4
    n_queues = 3

    def objectives(x):
        # Minimize average capacity and one mean squared service deficit per service.
        allocation = x.reshape(n_services, n_queues)
        deficits = np.mean((1 - allocation) ** 2, axis=1)
        return np.r_[x.mean(), deficits]

    n = n_services * n_queues
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="capacity"), objectives=objectives)

    # Rank solutions by two quantities, proximity to the ideal and crowding among neighbors.
    model = BiGE(epoch=5, pop_size=24, seed=42)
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

[M. Li, S. Yang, and X. Liu, Bi-goal evolution for many-objective optimization problems, Artificial Intelligence, 2015, 228: 45-65](https://doi.org/10.1016/j.artint.2015.06.007).

The sharing-function discussion immediately following the paper’s worked example assigns complementary multipliers of 0.5 and 1.5 at equal proximity. MATLAB gives both members 0.5 in that case. We draw one winner per tied pair as specified by the authors. Range normalization treats constant columns as zero.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/bige.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_bige.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_bige.py) · [Catalogue](index.md)
