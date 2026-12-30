# one-by-one EA

**Select one point at a time and defer neighbors and dominated points.** The first pass favors points near coordinate axes and then the ideal. Remaining passes reconsider deferred neighbors and dominated points in that order. `zeta` is the initial cosine-distance threshold. First-pass occupancy controls the next threshold. Mating compares selection rank and local isolation.

## Example

Run `python examples/algorithms/exam_onebyoneea.py` from the repository root after [installing MetaMoo](../README.md#installation).

```python
import numpy as np

from metamoo import FloatVar, OneByOneEA, Problem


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

    # Zeta initializes the control of how aggressively the solver defers nearby solutions.
    model = OneByOneEA(epoch=5, pop_size=24, seed=42, zeta=1.0)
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

[Y. Liu, D. Gong, J. Sun, and Y. Jin, A many-objective evolutionary algorithm using a one-by-one selection strategy, IEEE Transactions on Cybernetics, 2017, 47(9): 2689-2702](https://yiping0liu.github.io/pdf/1by1EA.pdf).

The authors describe de-emphasizing angular neighbors after each selection. We use the MATLAB cosine-distance convention (one minus similarity), order of deferrals and exponential adjustment. Zero vectors have finite distances. For small populations we use at least one neighbor in mating, where the snapshot can sum an empty slice.

[Python implementation](https://github.com/thieu1995/MetaMoo/blob/main/metamoo/algorithms/onebyoneea.py) · [Example](https://github.com/thieu1995/MetaMoo/blob/main/examples/algorithms/exam_onebyoneea.py) · [Tests](https://github.com/thieu1995/MetaMoo/blob/main/tests/algorithms/test_onebyoneea.py) · [Catalogue](index.md)
