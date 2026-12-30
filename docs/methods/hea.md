# HEA

**Hyper-dominance degree with direction coverage.** The smallest ratio of improvement to deterioration across competitors drives mating. Raise `max_threshold` to tighten the survivor filter over time. The objective ranges follow the surviving solutions.

## Example

Run `python examples/algorithms/exam_hea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import HEA, FloatVar, Problem


def build():
    """Return the problem and a seeded optimizer without running the search."""
    # Each service has several independent queues. A decision reserves a fraction
    # of the available capacity for every queue, ordered by service.
    n_services = 3
    n_queues = 4

    def objectives(x):
        # Minimize average capacity and one mean squared service deficit per service.
        allocation = x.reshape(n_services, n_queues)
        deficits = np.mean((1 - allocation) ** 2, axis=1)
        return np.r_[x.mean(), deficits]

    n = n_services * n_queues
    problem = Problem(FloatVar([0.0] * n, [1.0] * n, name="capacity"), objectives=objectives)

    # Use four objectives to see the effect of filtering. A zero threshold keeps weak trade-offs
    # throughout the run.
    model = HEA(epoch=5, pop_size=24, seed=42, max_threshold=0.05)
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

[Z. Liu, F. Han, Q. Ling, H. Han, and J. Jiang, A many-objective optimization evolutionary algorithm based on hyper-dominance degree, Swarm and Evolutionary Computation, 2023, 83: 101411](https://doi.org/10.1016/j.swevo.2023.101411).

The comparison ratio, rising threshold and angular coverage follow Liu et al. The supplied fill loop can reuse a selected index or exhaust all degrees. We mask covered indices and backfill by degree from the previous pool. Equal points are handled explicitly and constraints take precedence.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/hea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_hea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_hea.py) · [Catalogue](index.md)
