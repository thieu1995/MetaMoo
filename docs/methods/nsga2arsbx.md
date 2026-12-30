# NSGA-II+ARSBX

**Adapt the share of simulated binary crossovers performed in principal coordinates.** Pairs cross in the decision axes or the covariance eigenbasis. `probability` tracks the current share assigned to the original axes. Successful operator labels survive with their carriers. Use real-valued variables.

## Example

Run `python examples/algorithms/exam_nsga2arsbx.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import NSGA2ARSBX, FloatVar, Problem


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

    # Each pair crosses in the original axes or covariance axes. The split adapts after selection.
    model = NSGA2ARSBX(epoch=5, pop_size=25, seed=42)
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

[L. Pan, W. Xu, L. Li, C. He, and R. Cheng, Adaptive simulated binary crossover for rotated multi-objective optimization, Swarm and Evolutionary Computation, 2021, 60: 100759](https://doi.org/10.1016/j.swevo.2020.100759).

The article motivates adaptive recombination for rotated problems. We follow the snapshot’s logistic adaptation, covariance basis, SBX distribution index 2 and polynomial mutation. Rounding two independent pair counts can give more or fewer than N children. We allocate pairs once and trim one final child when N is odd. Inverse projection precedes bounded mutation.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/nsga2arsbx.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_nsga2arsbx.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_nsga2arsbx.py) · [Catalogue](index.md)
